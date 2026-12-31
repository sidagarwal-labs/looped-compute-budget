"""Training at a fixed compute budget, evaluation by cascade length, and sweeps."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import platform
import queue
import random
import shutil
import subprocess
import time
import traceback
from typing import Callable

import torch
from torch import nn

from loopbudget import pointer
from loopbudget.data import (ANSWER_FORMATS, EVAL_SEED, IGNORE, VOCAB, Problem,
                             cascade_probabilities, evaluation_set, input_length, sample_hard_train, sample_train,
                             to_tensors, training_pool)
from loopbudget.model import LoopedTransformer, block_order, exact_match, loss_for


SCHEDULES = ("cosine", "wsd")
WSD_COOLDOWN = 0.2


@dataclass(frozen=True)
class TrainConfig:
    digits: int = 4
    width: int = 128
    heads: int = 4
    blocks: int = 2
    loops: int = 1
    budget: int = 24_000
    batch_size: int = 64
    lr: float = 1e-3
    warmup: float = 0.05
    final_lr: float = 0.1
    weight_decay: float = 0.01
    init_seed: int = 0
    data_seed: int = 0
    evaluations: int = 10
    eval_per_bucket: int = 200
    train_max_cascade: int = 20
    answer_format: str = "plain"
    stop_accuracy: float | None = None
    cuda_graph: bool = False
    train_pool_size: int = 0
    placement: str = "whole"
    hard_mix: bool = False
    record_validation_outcomes: bool = False
    hard_percent: int | None = None
    pointer_nodes: int = pointer.NODES
    pointer_max_hop: int = 0
    hop_frontier: int = 0
    schedule: str = "cosine"

    def __post_init__(self) -> None:
        if self.is_pointer:
            if (self.digits != 0 or self.train_pool_size or self.train_max_cascade != 20
                    or self.stop_accuracy is not None or self.record_validation_outcomes):
                raise ValueError("Pointer tasks require digits=0 and no arithmetic data controls")
            pointer.task(self.pointer_nodes, self.pointer_max_hop)
            if self.hop_frontier < 0 or (self.hop_frontier and not self.pointer_max_hop):
                raise ValueError("A hop frontier needs pointer version 2 and a positive probe interval")
        elif not 1 <= self.digits <= 20:
            raise ValueError("digits must be between 1 and 20")
        elif self.pointer_nodes != pointer.NODES or self.pointer_max_hop or self.hop_frontier:
            raise ValueError("Pointer settings apply only to pointer tasks")
        if self.train_max_cascade < 0:
            raise ValueError("train_max_cascade must be non-negative")
        if self.train_pool_size < 0:
            raise ValueError("train_pool_size must be non-negative (0 means online sampling)")
        if self.hard_mix and (self.digits < 3 or self.batch_size % 4
                              or self.train_pool_size or self.max_cascade is not None):
            raise ValueError("Hard mix needs >=3 digits, a batch divisible by four and unrestricted online data")
        if self.hard_percent is not None and (
                type(self.hard_percent) is not int or self.hard_percent not in (0, 1, 5, 25)
                or self.hard_mix or self.digits < 3 or self.train_pool_size or self.max_cascade is not None):
            raise ValueError("Use 0, 1, 5 or 25 percent on unrestricted online addition without --hard-mix")
        if not self.is_pointer and self.answer_format not in ANSWER_FORMATS:
            raise ValueError(f"answer_format must be one of {ANSWER_FORMATS}")
        if min(self.blocks, self.loops, self.batch_size, self.evaluations,
               self.eval_per_bucket) < 1:
            raise ValueError("blocks, loops, batch size, and evaluation counts must be positive")
        if self.budget < 1 or (self.budget * self.plain_length) % (
                self.applications * self.length):
            raise ValueError("budget x plain length must be a multiple of applied depth x "
                             "length, so every run gets exactly the same compute")
        if self.evaluations > self.steps:
            raise ValueError("evaluations cannot exceed the number of optimizer steps")
        if not (math.isfinite(self.lr) and self.lr > 0 and 0 <= self.warmup < 1
                and 0 < self.final_lr <= 1 and self.weight_decay >= 0):
            raise ValueError("Use lr > 0, 0 <= warmup < 1, 0 < final_lr <= 1, weight_decay >= 0")
        if self.stop_accuracy is not None and not 0 <= self.stop_accuracy <= 1:
            raise ValueError("stop_accuracy must be between 0 and 1, or None")
        if self.schedule not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}")
        if self.schedule == "wsd" and max(1, round(self.warmup * self.steps)) >= wsd_decay_start(self.steps):
            raise ValueError("Warmup must end before the WSD cooldown starts")

    def as_dict(self) -> dict:
        """Keep the original representation for frozen whole-stack, uniform-data studies."""
        result = asdict(self)
        if self.placement == "whole":
            del result["placement"]
        if not self.hard_mix:
            del result["hard_mix"]
        if not self.record_validation_outcomes:
            del result["record_validation_outcomes"]
        if self.hard_percent is None:
            del result["hard_percent"]
        for key, default in (("pointer_nodes", pointer.NODES), ("pointer_max_hop", 0), ("hop_frontier", 0),
                             ("schedule", "cosine")):
            if result[key] == default:
                del result[key]
        return result

    @property
    def is_pointer(self) -> bool:
        return self.answer_format in pointer.FORMATS

    @property
    def task(self) -> pointer.Task:
        return pointer.task(self.pointer_nodes, self.pointer_max_hop)

    @property
    def vocab_size(self) -> int:
        return self.task.vocab_size if self.is_pointer else len(VOCAB)

    @property
    def buckets(self) -> tuple[int, ...]:
        return self.task.hops if self.is_pointer else tuple(range(self.digits + 1))

    @property
    def applications(self) -> int:
        return len(block_order(self.blocks, self.loops, self.placement))

    @property
    def length(self) -> int:
        """Tokens per training example in this answer format."""
        if self.is_pointer:
            return pointer.length(self.answer_format == "trace", self.task)
        return input_length(self.digits, self.answer_format)

    @property
    def plain_length(self) -> int:
        return self.task.prompt if self.is_pointer else input_length(self.digits, "plain")

    @property
    def steps(self) -> int:
        """Optimizer steps: the budget is spent on depth (loops) or on more updates.

        Budgets count block-steps at the plain answer length; a longer answer format gets
        proportionally fewer steps, so training FLOPs stay matched."""
        return self.budget * self.plain_length // (self.applications * self.length)

    @property
    def max_cascade(self) -> int | None:
        """Longest cascade allowed in training data, or None when nothing is held out."""
        return self.train_max_cascade if self.train_max_cascade < self.digits else None


def run_name(config: TrainConfig) -> str:
    name = f"b{config.blocks}-l{config.loops}-B{config.budget}-lr{config.lr:g}-s{config.init_seed}"
    if config.width != 128 or config.heads != 4:
        name += f"-w{config.width}-h{config.heads}"
    if config.digits != 4:
        name += f"-n{config.digits}"
    if config.train_pool_size:
        name += f"-p{config.train_pool_size}"
    if config.placement != "whole":
        name += f"-{config.placement}"
    if config.hard_mix:
        name += "-hardmix"
    if config.hard_percent is not None:
        name += f"-mix{config.hard_percent}"
    if config.record_validation_outcomes:
        name += "-cost95"
    if config.data_seed != config.init_seed:
        name += f"-d{config.data_seed}"
    if config.max_cascade is not None:
        name += f"-c{config.max_cascade}"
    if config.answer_format != "plain":
        name += f"-{config.answer_format}"
    if config.pointer_nodes != pointer.NODES:
        name += f"-N{config.pointer_nodes}"
    if config.pointer_max_hop:
        name += f"-k{config.pointer_max_hop}"
    if config.hop_frontier:
        name += f"-f{config.hop_frontier}"
    if config.schedule != "cosine":
        name += f"-{config.schedule}"
    return name + ("-graph" if config.cuda_graph else "")


def wsd_decay_start(steps: int) -> int:
    """Last step at the peak rate of a warmup-stable-decay schedule."""
    return steps - round(WSD_COOLDOWN * steps)


def learning_rate(config: TrainConfig, step: int) -> float:
    """Linear warmup, then cosine decay to final_lr x lr at the last step.

    The "wsd" schedule holds the peak rate after warmup and decays linearly to the same
    final rate over the last WSD_COOLDOWN of steps (Hägele et al., 2024)."""
    warmup = max(1, round(config.warmup * config.steps))
    if step <= warmup:
        return config.lr * step / warmup
    if config.schedule == "wsd":
        start = wsd_decay_start(config.steps)
        if step <= start:
            return config.lr
        return config.lr * (1 - (1 - config.final_lr) * (step - start) / (config.steps - start))
    progress = (step - warmup) / max(1, config.steps - warmup)
    return config.lr * (config.final_lr + (1 - config.final_lr) * 0.5 * (1 + math.cos(math.pi * progress)))


def training_flops(config: TrainConfig) -> float:
    """Approximate: 3 x forward matmul FLOPs. Ignores norms, softmax, biases, embeddings."""
    length = config.length
    applications = config.applications
    forward = (2 * (applications * 12 * config.width**2 + config.width * config.vocab_size)
               + applications * 4 * length * config.width)
    return 3.0 * forward * length * config.batch_size * config.steps


def score_buckets(model: LoopedTransformer, buckets: dict[int, list[Problem]],
                  device: torch.device, loops: int | None = None,
                  answer_format: str = "plain") -> dict:
    scores = {}
    for cascade, problems in buckets.items():
        correct = exact_match(model, problems, device, loops, answer_format=answer_format)
        scores[str(cascade)] = {"n": len(correct), "correct": sum(correct),
                                "accuracy": sum(correct) / len(correct),
                                "outcomes": "".join("1" if ok else "0" for ok in correct)}
    accuracies = [scores[str(k)]["accuracy"] for k in sorted(buckets)]
    weights = cascade_probabilities(len(buckets) - 1)
    return {"buckets": scores, "summary": {
        "natural": sum(w * a for w, a in zip(weights, accuracies)),
        "macro": sum(accuracies) / len(accuracies)}}


@torch.no_grad()
def bucket_losses(model: LoopedTransformer, buckets: dict[int, list[Problem]],
                  device: torch.device, loops: int | None = None,
                  answer_format: str = "plain", batch_size: int = 1024) -> dict[str, float]:
    """Teacher-forced mean cross-entropy (nats) per scored output token, by cascade bucket."""
    model.eval()
    losses = {}
    for cascade, problems in buckets.items():
        total, tokens = 0.0, 0
        for offset in range(0, len(problems), batch_size):
            inputs, targets = to_tensors(problems[offset:offset + batch_size], device,
                                         answer_format)
            logits = model(inputs, loops).reshape(-1, len(VOCAB))
            total += nn.functional.cross_entropy(logits, targets.reshape(-1),
                                                 ignore_index=IGNORE, reduction="sum").item()
            tokens += int((targets != IGNORE).sum())
        losses[str(cascade)] = total / tokens
    return losses


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; check the PyTorch build and driver")
    return torch.device(name)


def environment(device: torch.device) -> dict:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    cwd=root, capture_output=True, text=True,
                                    check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "git_commit": commit, "git_dirty": dirty}


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class DivergedError(RuntimeError):
    """Training loss became NaN or infinite."""


def initial_state(config: TrainConfig,
                  device: torch.device) -> tuple[LoopedTransformer, random.Random]:
    """Weights depend only on init_seed; the stream of training batches only on data_seed."""
    torch.manual_seed(config.init_seed)
    model = LoopedTransformer(config.width, config.heads, config.blocks, config.loops, config.placement,
                              config.vocab_size)
    return model.to(device), random.Random(f"train:{config.digits}:{config.data_seed}")


@lru_cache(maxsize=None)
def _training_stream(device_index: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device_index)


class _CudaGraphStep:
    """Capture a fixed-shape FP32 step, including AdamW, clipping and loss accumulation."""

    def __init__(self, model: LoopedTransformer, config: TrainConfig, device: torch.device,
                 running_loss: torch.Tensor) -> None:
        self.model = model
        self.running_loss = running_loss
        if config.is_pointer:
            self.inputs = torch.zeros((config.batch_size, config.length), dtype=torch.long, device=device)
            self.targets = torch.zeros_like(self.inputs)
        else:
            self.inputs, self.targets = to_tensors(
                [Problem(0, 0, config.digits)] * config.batch_size, device, config.answer_format)
        self.lr = torch.tensor(config.lr, device=device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr,
                                          weight_decay=config.weight_decay, capturable=True)
        parameters = list(model.parameters())
        initial = [parameter.detach().clone() for parameter in parameters]
        model.train()
        # Reuse the stream so repeated runs do not accumulate per-stream GPU workspaces.
        index = torch.cuda.current_device() if device.index is None else device.index
        stream = _training_stream(index)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._step()
        torch.cuda.current_stream(device).wait_stream(stream)

        # AdamW must allocate its state before capture, or replay would reinitialize it.
        # Warm-up must not spend any of the training budget or consume the training RNG.
        with torch.no_grad():
            for parameter, saved in zip(parameters, initial):
                parameter.copy_(saved)
            for state in self.optimizer.state.values():
                for value in state.values():
                    value.zero_()
            running_loss.zero_()
        torch.cuda.synchronize(device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._step()

    def _step(self) -> None:
        loss = loss_for(self.model, self.inputs, self.targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.running_loss.add_(loss.detach())

    def __call__(self, inputs: torch.Tensor, targets: torch.Tensor, lr: float) -> None:
        self.inputs.copy_(inputs)
        self.targets.copy_(targets)
        self.lr.fill_(lr)
        self.graph.replay()


def train(config: TrainConfig, output: Path, device: torch.device,
          log: Callable[[str], None] = print) -> dict:
    """Train once, evaluating validation buckets at evenly spaced steps.

    With `stop_accuracy` set, training ends at the first evaluation where cascade-0
    validation accuracy reaches it (docs/protocol-5.md)."""
    if config.cuda_graph and device.type != "cuda":
        raise ValueError("cuda_graph requires a CUDA device; use --device cuda")
    if (output / "metrics.json").exists():
        raise FileExistsError(f"{output} already holds a finished run")
    output.mkdir(parents=True, exist_ok=True)
    return _train(config, output, device, log, prefix=0)


def validation_prefix(config: TrainConfig, device: torch.device, checkpoints: int,
                      log: Callable[[str], None] = print) -> dict:
    """Observe a prefix of the original schedule without saving weights or full-run metrics."""
    if not 1 <= checkpoints < config.evaluations or config.stop_accuracy is not None:
        raise ValueError("Stop at an intermediate checkpoint without an early-stopping target")
    if config.cuda_graph and device.type != "cuda":
        raise ValueError("cuda_graph requires a CUDA device; use --device cuda")
    return _train(config, None, device, log, prefix=checkpoints)


def _train(config: TrainConfig, output: Path | None, device: torch.device,
           log: Callable[[str], None], *, prefix: int) -> dict:
    validation = {} if config.is_pointer else evaluation_set("validation", config.digits, config.eval_per_bucket)
    model, rng = initial_state(config, device)
    percent = 25 if config.hard_mix else config.hard_percent
    hard_rng = random.Random(f"hard:{config.digits}:{config.data_seed}") if percent else None
    reserved = 0
    counts = {str(k): 0 for k in config.buckets}
    traversed = {str(k): 0 for k in range(2, config.digits)}
    optimizer = (None if config.cuda_graph else torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay))
    parameters = sum(p.numel() for p in model.parameters())
    evaluate_at = {math.ceil(config.steps * i / config.evaluations)
                   for i in range(1, config.evaluations + 1)}
    name = output.name if output is not None else "validation prefix"
    log(f"{name}: parameters={parameters:,} steps={config.steps:,} "
        f"block_applications={config.applications} device={device}")
    pool, pool_used = None, bytearray()
    data_setup_seconds = 0.0
    pool_hash = None
    pool_cascades = {str(k): 0 for k in range(config.digits + 1)}
    if config.train_pool_size:
        data_started = time.perf_counter()
        pool = training_pool(config.digits, config.train_pool_size, config.data_seed,
                             config.max_cascade)
        pool_used = bytearray(len(pool))
        digest = hashlib.sha256()
        for problem in pool:
            digest.update(f"{problem.a},{problem.b};".encode("ascii"))
            pool_cascades[str(problem.cascade)] += 1
        pool_hash = digest.hexdigest()
        data_setup_seconds = time.perf_counter() - data_started
        log(f"  training pool ready: pairs={len(pool):,} setup={data_setup_seconds:.3f}s")
    history: list[dict] = []
    frontier = 1 if config.hop_frontier else None
    unlocked: list[dict] = [{"step": 0, "hop": 1}] if frontier else []
    scores: dict = {}
    stopped_at = None
    running_loss, losses, train_seconds = torch.zeros((), device=device), 0, 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    graph_step = None
    graph_setup_seconds = 0.0
    if config.cuda_graph:
        synchronize(device)
        setup_started = time.perf_counter()
        graph_step = _CudaGraphStep(model, config, device, running_loss)
        synchronize(device)
        graph_setup_seconds = time.perf_counter() - setup_started
        log(f"  CUDA graph ready: setup={graph_setup_seconds:.3f}s; capturable AdamW")
    synchronize(device)
    started = time.perf_counter()
    for step in range(1, config.steps + 1):
        model.train()
        if optimizer is not None:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(config, step)
        if config.is_pointer:
            spec = config.task
            walks = [pointer.sample(rng, spec=spec, max_hop=frontier) for _ in range(config.batch_size)]
            for walk in walks:
                counts[str(walk.hops)] += 1
            inputs, targets = pointer.tensors(walks, device, config.answer_format == "trace", spec)
        else:
            if pool is None:
                problems = [sample_train(rng, config.digits, config.max_cascade)
                            for _ in range(config.batch_size)]
                if hard_rng is not None and percent:
                    # Cumulative quotas represent 1% even when a batch has fewer than 100 draws.
                    count = step * config.batch_size * percent // 100 - reserved
                    if count:
                        problems[-count:] = [sample_hard_train(hard_rng, config.digits) for _ in range(count)]
                        reserved += count
                if config.hard_percent is not None:
                    for problem in problems:
                        k = problem.cascade
                        counts[str(k)] += 1
                        if 2 <= k < config.digits and problem.ripple == k:
                            traversed[str(k)] += 1
            else:
                indices = [rng.randrange(len(pool)) for _ in range(config.batch_size)]
                for index in indices:
                    pool_used[index] = 1
                problems = [pool[index] for index in indices]
            inputs, targets = to_tensors(problems, device, config.answer_format)
        if graph_step is not None:
            graph_step(inputs, targets, learning_rate(config, step))
        else:
            assert optimizer is not None
            loss = loss_for(model, inputs, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.detach()
        losses += 1
        if frontier is not None and frontier < max(config.buckets) and step % config.hop_frontier == 0:
            probed = pointer.score(model, {frontier: pointer.probe(config.task, frontier)}, device,
                                   config.answer_format == "trace", spec=config.task)
            if probed["buckets"][str(frontier)]["accuracy"] >= pointer.FRONTIER_TARGET:
                frontier += 1
                unlocked.append({"step": step, "hop": frontier})
                log(f"  step={step:>6} frontier: training hops 1-{frontier}")
        if step in evaluate_at:
            synchronize(device)
            train_seconds += time.perf_counter() - started
            mean_loss = running_loss.item() / losses
            if not math.isfinite(mean_loss):
                raise DivergedError(f"Non-finite training loss by step {step}")
            running_loss.zero_()
            losses = 0
            if config.is_pointer:
                scores = pointer.score(model, pointer.evaluation("validation", config.eval_per_bucket, EVAL_SEED,
                                                                 config.task),
                                       device, config.answer_format == "trace", spec=config.task)
            else:
                scores = score_buckets(model, validation, device, answer_format=config.answer_format)
            history.append({
                "step": step,
                "block_steps": round(step * config.applications * config.length
                                     / config.plain_length),
                "lr": learning_rate(config, step), "train_loss": mean_loss,
                "train_seconds": train_seconds,
                "validation": {k: s["accuracy"] for k, s in scores["buckets"].items()},
                **({"frontier": frontier} if frontier else {}),
                **scores["summary"]})
            if config.record_validation_outcomes:
                history[-1]["outcomes"] = {k: s["outcomes"] for k, s in scores["buckets"].items()}
            log(f"  step={step:>6} loss={mean_loss:.4f} "
                f"natural={scores['summary']['natural']:.3f} "
                + " ".join(f"c{k}={s['accuracy']:.2f}" for k, s in scores["buckets"].items()))
            if len(history) == prefix:
                return history[-1]
            if (config.stop_accuracy is not None
                    and scores["buckets"]["0"]["accuracy"] >= config.stop_accuracy):
                stopped_at = step
                log(f"  stopped: cascade-0 accuracy >= {config.stop_accuracy:g}")
                break
            synchronize(device)
            started = time.perf_counter()
    assert output is not None
    torch.save({"version": 1, "config": config.as_dict(), "model": model.state_dict()},
               output / "checkpoint.pt")
    result = {
        "config": config.as_dict(), "steps": config.steps, "parameters": parameters,
        "block_applications": config.applications,
        "approx_training_flops": training_flops(config), "train_seconds": train_seconds,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda" else None,
        "history": history, "validation": scores, "environment": environment(device),
        "sampled_examples": history[-1]["step"] * config.batch_size,
        "checkpoint_sha256": hashlib.sha256((output / "checkpoint.pt").read_bytes()).hexdigest(),
    }
    if config.stop_accuracy is not None:
        result["stopped_at"] = stopped_at
    if config.hop_frontier:
        result["frontier"] = unlocked
    if config.cuda_graph:
        result["cuda_graph_setup_seconds"] = graph_setup_seconds
    if pool is not None:
        result.update(data_setup_seconds=data_setup_seconds, data_pool_sha256=pool_hash,
                      data_pool_unique_seen=sum(pool_used), data_pool_cascades=pool_cascades)
    if config.hard_percent is not None:
        result.update(reserved_draws=reserved, training_cascades=counts, training_ripples=traversed)
    if config.is_pointer:
        result["training_hops"] = counts
    write_json(output / "metrics.json", result)
    return result


def find_runs(path: Path) -> list[Path]:
    """A finished run directory, or every finished run directly inside `path`."""
    if (path / "metrics.json").exists():
        return [path]
    runs = sorted(child for child in path.iterdir() if (child / "metrics.json").exists())
    if not runs:
        raise FileNotFoundError(f"No finished runs (metrics.json) in {path}")
    return runs


def load_run(run: Path, device: torch.device) -> tuple[TrainConfig, LoopedTransformer]:
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError(f"Unsupported checkpoint version in {run}")
    config = TrainConfig(**checkpoint["config"])
    model = LoopedTransformer(config.width, config.heads, config.blocks, config.loops, config.placement,
                              config.vocab_size)
    model.load_state_dict(checkpoint["model"])
    return config, model.to(device)


def evaluate_run(run: Path, split: str, device: torch.device, per_bucket: int,
                 loops: list[int] | None = None, force: bool = False,
                 eval_seed: int = EVAL_SEED) -> Path:
    """Score one run per cascade bucket; `loops` evaluates other test-time loop counts."""
    path = run / (f"eval-{split}.json" if loops is None else f"eval-{split}-depth.json")
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to replace it")
    config, model = load_run(run, device)
    counts = loops or [config.loops]
    if config.is_pointer:
        walks = pointer.evaluation(split, per_bucket, eval_seed, config.task)
        results = {str(n): pointer.score(model, walks, device, config.answer_format == "trace", n, config.task)
                   for n in counts}
    else:
        buckets = evaluation_set(split, config.digits, per_bucket, eval_seed)
        results = {str(n): score_buckets(model, buckets, device, n, config.answer_format) for n in counts}
    write_json(path, {
        "split": split, "per_bucket": per_bucket, "eval_seed": eval_seed,
        "trained_loops": config.loops,
        "checkpoint_sha256": hashlib.sha256((run / "checkpoint.pt").read_bytes()).hexdigest(),
        "results": results,
    })
    return path


def evaluate_losses(run: Path, split: str, device: torch.device, per_bucket: int,
                    eval_seed: int = EVAL_SEED) -> Path:
    """Write eval-<split>-loss.json: per-bucket output-token loss at the trained loop count."""
    path = run / f"eval-{split}-loss.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; delete it deliberately to rescore")
    config, model = load_run(run, device)
    if config.is_pointer:
        losses = pointer.losses(model, pointer.evaluation(split, per_bucket, eval_seed, config.task), device,
                                config.answer_format == "trace", config.task)
    else:
        buckets = evaluation_set(split, config.digits, per_bucket, eval_seed)
        losses = bucket_losses(model, buckets, device, answer_format=config.answer_format)
    write_json(path, {
        "split": split, "per_bucket": per_bucket, "eval_seed": eval_seed,
        "trained_loops": config.loops,
        "checkpoint_sha256": hashlib.sha256((run / "checkpoint.pt").read_bytes()).hexdigest(),
        "losses": losses,
    })
    return path


def sweep(base: TrainConfig, output: Path, blocks: list[int], loops: list[int],
          budgets: list[int], lrs: list[float], seeds: list[int], device: torch.device,
          log: Callable[[str], None] = print, workers: int = 1) -> list[Path]:
    """Train every combination, seed by seed; finished runs are skipped, partial ones redone.

    A diverged run leaves `failed.json` (see docs/protocol.md) and the sweep moves on.
    With workers > 1, that many processes share the device and each takes the next pending
    run; their log lines start with "[w<worker>] ". A run's result does not depend on the
    worker count. Run one sweep per output directory at a time."""
    if base.cuda_graph and device.type != "cuda":
        raise ValueError("cuda_graph requires a CUDA device; use --device cuda")
    if output.is_dir():
        for path in sorted(output.glob("*/*.json")):
            if path.name not in ("metrics.json", "failed.json"):
                continue
            previous = json.loads(path.read_text(encoding="utf-8"))["config"]
            if previous.get("cuda_graph", False) != base.cuda_graph:
                raise ValueError("Eager and CUDA-graph runs require separate sweep output "
                                 f"directories; conflicting run: {path.parent}")
    configs = [replace(base, blocks=b, loops=l, budget=budget, lr=lr, init_seed=seed,
                       data_seed=seed)
               for seed, budget, b, l, lr in product(seeds, budgets, blocks, loops, lrs)]
    runs, pending = [], []
    for index, config in enumerate(configs, 1):
        run = output / run_name(config)
        runs.append(run)
        label = f"[{index}/{len(configs)}] "
        if (run / "metrics.json").exists() or (run / "failed.json").exists():
            saved = run / ("metrics.json" if (run / "metrics.json").exists() else "failed.json")
            previous = TrainConfig(**json.loads(saved.read_text(encoding="utf-8"))["config"])
            if previous != config:
                raise ValueError(f"{run} has a different training config; use a new output "
                                 "directory rather than reusing its result")
            log(label + f"skip finished {run.name}")
        elif workers > 1:
            pending.append((label + run.name, config, run))
        else:
            _train_or_record(label + run.name, config, run, device, log)
    if pending:
        _train_parallel(pending, device, log, workers)
    return runs


def _train_or_record(label: str, config: TrainConfig, run: Path, device: torch.device,
                     log: Callable[[str], None]) -> None:
    if run.exists():
        shutil.rmtree(run)
    log(label)
    try:
        train(config, run, device, log)
    except DivergedError as error:
        write_json(run / "failed.json", {"config": config.as_dict(), "error": str(error),
                                        "environment": environment(device)})
        log(f"  diverged: {error}")


def _sweep_worker(worker: int, tasks, messages, device: str) -> None:
    """Child process of a parallel sweep: trains queued runs until it receives None."""
    def log(line: str) -> None:
        messages.put(("log", worker, line))

    try:
        while (task := tasks.get()) is not None:
            _train_or_record(*task, torch.device(device), log)
    except BaseException:
        messages.put(("error", worker, traceback.format_exc()))
        return
    messages.put(("exit", worker, None))


def _train_parallel(pending: list[tuple[str, TrainConfig, Path]], device: torch.device,
                    log: Callable[[str], None], workers: int) -> None:
    """Spread runs over worker processes; only this process writes the log."""
    context = multiprocessing.get_context("spawn")
    tasks, messages = context.Queue(), context.Queue()
    count = min(workers, len(pending))
    for task in pending + [None] * count:
        tasks.put(task)
    processes = {worker: context.Process(target=_sweep_worker, daemon=True,
                                         args=(worker, tasks, messages, str(device)))
                 for worker in range(1, count + 1)}
    for process in processes.values():
        process.start()
    active = set(processes)
    try:
        while active:
            try:
                kind, worker, text = messages.get(timeout=1.0)
            except queue.Empty:
                dead = [w for w in active if processes[w].exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(f"Sweep worker {dead[0]} exited with code "
                                       f"{processes[dead[0]].exitcode}") from None
                continue
            if kind == "log":
                log(f"[w{worker}] {text}")
            elif kind == "exit":
                active.discard(worker)
            else:
                raise RuntimeError(f"Sweep worker {worker} failed:\n{text}")
    finally:
        for process in processes.values():
            if process.is_alive():
                process.terminate()
            process.join()


def timestamped_log(path: Path | None = None) -> Callable[[str], None]:
    """print() with a timestamp, also appended to `path`: the line format the dashboard reads."""
    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        if path is not None:
            with path.open("a", encoding="utf-8") as file:
                file.write(line + "\n")

    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
    return log
