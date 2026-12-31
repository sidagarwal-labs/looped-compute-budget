"""Train several same-shaped runs at once as one stacked model (Experiment 14).

Members may differ only in learning rate and seeds. Each keeps its own initial weights, batch
stream, gradient clipping, AdamW state and schedule, so in exact arithmetic every member follows
the trajectory train() would give it. Each member writes the checkpoint.pt and metrics.json that
train() writes, so the existing scoring and record checks apply unchanged.

"fp16" runs matrix products and attention in half precision under autocast, with float32 master
weights, norms, logits and loss, and a dynamic loss scale per member: a member whose gradients
overflow skips that update, like torch.amp.GradScaler.
"""

from contextlib import nullcontext
from dataclasses import fields
import hashlib
import math
from pathlib import Path
import random
import time
from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from loopbudget.data import IGNORE, VOCAB, Problem, evaluation_set, output_text, sample_train
from loopbudget.model import CONTEXT, LoopedTransformer
from loopbudget.train import (TrainConfig, _training_stream, environment, initial_state, learning_rate,
                              score_buckets, synchronize, training_flops, write_json)


PRECISIONS = ("fp32", "fp16")
MEMBER_FIELDS = ("lr", "init_seed", "data_seed")
BETAS = (0.9, 0.999)
EPS = 1e-8
MAX_NORM = 1.0
INIT_SCALE = 2.0 ** 16
GROWTH_INTERVAL = 2000
_CODES = torch.full((128,), -1, dtype=torch.long)
for _index, _char in enumerate(VOCAB):
    _CODES[ord(_char)] = _index


def check_group(configs: list[TrainConfig]) -> None:
    if not configs:
        raise ValueError("A group needs at least one member")
    base = configs[0]
    for config in configs:
        for field in fields(TrainConfig):
            if field.name not in MEMBER_FIELDS and getattr(config, field.name) != getattr(base, field.name):
                raise ValueError(f"Group members must share {field.name}")
    if (base.is_pointer or base.train_pool_size or base.hard_mix or base.hard_percent is not None
            or base.stop_accuracy is not None):
        raise ValueError("Stacked training supports online addition without pools, hard mixes or early stops")
    if len({(c.lr, c.init_seed, c.data_seed) for c in configs}) != len(configs):
        raise ValueError("Duplicate group member")


def encode_batch(problems: list[Problem], answer_format: str = "plain") -> torch.Tensor:
    """Token ids of each full sequence, exactly as data.encode gives them, without a per-character loop."""
    text = "".join(p.prompt + output_text(p, answer_format) for p in problems)
    codes = torch.frombuffer(bytearray(text, "ascii"), dtype=torch.uint8)
    return _CODES[codes.long()].view(len(problems), -1)


def _key(name: str) -> str:
    return name.replace(".", "__")


class StackedTransformer(nn.Module):
    """K LoopedTransformers of one shape; every weight gains a leading member dimension."""

    def __init__(self, models: list[LoopedTransformer]) -> None:
        super().__init__()
        first = models[0]
        self.members = len(models)
        self.width = first.embedding.embedding_dim
        self.vocab = first.embedding.num_embeddings
        self.heads = first.blocks[0].heads
        self.order = first.order
        self.names = [name for name, _ in first.named_parameters()]
        states = [dict(model.named_parameters()) for model in models]
        for name in self.names:
            self.register_parameter(_key(name), nn.Parameter(torch.stack([s[name].detach() for s in states])))
        self.register_buffer("positional", first.positional.detach().clone())
        self.register_buffer("offsets", torch.arange(self.members, device=first.positional.device) * self.vocab)

    def weight(self, name: str) -> torch.Tensor:
        return getattr(self, _key(name))

    def member_state(self, member: int) -> dict[str, torch.Tensor]:
        """One member's weights under LoopedTransformer's state_dict names."""
        state = {name: self.weight(name)[member].detach() for name in self.names}
        state["positional"] = self.positional
        return state

    def _linear(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return torch.baddbmm(self.weight(name + ".bias").unsqueeze(1), x,
                             self.weight(name + ".weight").transpose(1, 2))

    def _norm(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return torch.addcmul(self.weight(name + ".bias").unsqueeze(1), F.layer_norm(x, (self.width,)),
                             self.weight(name + ".weight").unsqueeze(1))

    def _block(self, index: int, hidden: torch.Tensor, batch: int, length: int) -> torch.Tensor:
        prefix, members, size = f"blocks.{index}.", self.members, self.width // self.heads
        q, k, v = [part.reshape(members * batch, length, self.heads, size).transpose(1, 2)
                   for part in self._linear(self._norm(hidden, prefix + "norm1"), prefix + "qkv").chunk(3, dim=-1)]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        hidden = hidden + self._linear(attended.transpose(1, 2).reshape(members, batch * length, self.width),
                                       prefix + "projection")
        inner = F.gelu(self._linear(self._norm(hidden, prefix + "norm2"), prefix + "mlp.0"))
        return hidden + self._linear(inner, prefix + "mlp.2")

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """[members, batch, length] tokens to [members, batch, length, vocab] logits."""
        members, batch, length = tokens.shape
        if length > CONTEXT:
            raise ValueError(f"Sequence exceeds context limit {CONTEXT}")
        table = self.weight("embedding.weight").reshape(members * self.vocab, self.width)
        hidden = F.embedding(tokens + self.offsets.view(members, 1, 1), table) + self.positional[:length]
        hidden = hidden.reshape(members, batch * length, self.width)
        for index in self.order:
            hidden = self._block(index, hidden, batch, length)
        return self._linear(self._norm(hidden, "norm"), "head").view(members, batch, length, self.vocab)


def member_losses(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Each member's mean cross-entropy over its scored tokens, as loss_for computes it."""
    members = logits.shape[0]
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    flat = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=IGNORE, reduction="none")
    return flat.view(members, -1).sum(1) / (targets != IGNORE).reshape(members, -1).sum(1)


def _per_member(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return values.view(-1, *([1] * (like.dim() - 1)))


class StackedAdamW:
    """torch.optim.AdamW applied to each member separately, with a learning-rate tensor per member.

    A member whose `active` flag is false keeps its weights, moments and step count."""

    def __init__(self, params: list[nn.Parameter], members: int, weight_decay: float) -> None:
        device = params[0].device
        self.params, self.weight_decay = params, weight_decay
        self.lr = torch.zeros(members, device=device)
        self.steps = torch.zeros(members, device=device)
        self.exp_avg = [torch.zeros_like(p) for p in params]
        self.exp_avg_sq = [torch.zeros_like(p) for p in params]

    def reset(self) -> None:
        self.steps.zero_()
        for state in self.exp_avg + self.exp_avg_sq:
            state.zero_()

    @torch.no_grad()
    def step(self, grads: list[torch.Tensor], active: torch.Tensor | None = None) -> None:
        beta1, beta2 = BETAS
        self.steps.add_(1 if active is None else active.float())
        step_size = self.lr / (1 - torch.pow(beta1, self.steps))
        correction = (1 - torch.pow(beta2, self.steps)).sqrt()
        decay = 1 - self.lr * self.weight_decay
        for p, g, m, v in zip(self.params, grads, self.exp_avg, self.exp_avg_sq):
            new_m = torch.lerp(m, g, 1 - beta1)
            new_v = v * beta2 + (1 - beta2) * g * g
            denom = new_v.sqrt() / _per_member(correction, p) + EPS
            new_p = p * _per_member(decay, p) - _per_member(step_size, p) * new_m / denom
            if active is not None:
                keep = _per_member(active, p)
                new_m, new_v, new_p = (torch.where(keep, new, old) for new, old in ((new_m, m), (new_v, v), (new_p, p)))
            m.copy_(new_m)
            v.copy_(new_v)
            p.copy_(new_p)


class _StackedStep:
    """One update of every member, replayed as a single CUDA graph when the configs ask for one."""

    def __init__(self, model: StackedTransformer, configs: list[TrainConfig], device: torch.device,
                 precision: str, compiled: bool = False) -> None:
        base, members = configs[0], len(configs)
        self.model, self.fp16, self.device = model, precision == "fp16", device
        self.params = list(model.parameters())
        self.optimizer = StackedAdamW(self.params, members, base.weight_decay)
        self.schedule = torch.tensor([[learning_rate(c, s) for c in configs] for s in range(1, base.steps + 1)],
                                     dtype=torch.float32, device=device)
        self.counter = torch.zeros(1, dtype=torch.long, device=device)
        blank = encode_batch([Problem(0, 0, base.digits)] * base.batch_size, base.answer_format)
        self.sequences = blank.expand(members, -1, -1).contiguous().to(device)
        prompt = len(Problem(0, 0, base.digits).prompt)
        self.prompt_mask = torch.arange(blank.shape[1] - 1, device=device) < prompt - 1
        self.running = torch.zeros(members, device=device)
        self.counted = torch.zeros(members, device=device)
        self.scale = torch.ones(members, device=device)
        self.growth = torch.zeros(members, device=device)
        self.forward = torch.compile(model) if compiled else model
        self.graph = None
        self._reset()
        if base.cuda_graph:
            initial = [p.detach().clone() for p in self.params]
            stream = _training_stream(torch.cuda.current_device() if device.index is None else device.index)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._step()
            torch.cuda.current_stream(device).wait_stream(stream)
            # Warm-up must not spend any of the training budget: restore every member exactly.
            with torch.no_grad():
                for p, saved in zip(self.params, initial):
                    p.copy_(saved)
            self._reset()
            torch.cuda.synchronize(device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._step()

    def _reset(self) -> None:
        self.optimizer.reset()
        self.counter.zero_()
        self.running.zero_()
        self.counted.zero_()
        self.growth.zero_()
        self.scale.fill_(INIT_SCALE if self.fp16 else 1.0)

    def _step(self) -> None:
        self.optimizer.lr.copy_(self.schedule.index_select(0, self.counter).view(-1))
        self.counter.add_(1)
        inputs = self.sequences[..., :-1]
        targets = self.sequences[..., 1:].masked_fill(self.prompt_mask, IGNORE)
        with torch.autocast(self.device.type, dtype=torch.float16) if self.fp16 else nullcontext():
            logits = self.forward(inputs)
        losses = member_losses(logits, targets)
        for p in self.params:
            p.grad = None
        (losses * self.scale).sum().backward()
        grads = [p.grad for p in self.params]
        with torch.no_grad():
            if self.fp16:
                inverse = self.scale.reciprocal()
                for g in grads:
                    g.mul_(_per_member(inverse, g))
            norm = torch.stack([g.pow(2).flatten(1).sum(1) for g in grads]).sum(0).sqrt()
            coefficient = (MAX_NORM / (norm + 1e-6)).clamp(max=1.0)
            for g in grads:
                g.mul_(_per_member(coefficient, g))
            if not self.fp16:
                self.optimizer.step(grads)
                self.running.add_(losses.detach())
                self.counted.add_(1)
                return
            finite = torch.isfinite(norm)
            self.optimizer.step(grads, finite)
            self.running.add_(torch.where(finite, losses.detach(), 0.0))
            self.counted.add_(finite.float())
            self.growth.copy_(torch.where(finite, self.growth + 1, 0.0))
            grow = self.growth >= GROWTH_INTERVAL
            self.scale.copy_(torch.where(finite, torch.where(grow, self.scale * 2, self.scale), self.scale * 0.5))
            self.growth.masked_fill_(grow, 0.0)

    def __call__(self) -> None:
        if self.graph is not None:
            self.graph.replay()
        else:
            self._step()


class _Feed:
    """Each member's own batch stream; members that share a data seed share the sampled batch.

    On CUDA, batches are staged in two pinned buffers and copied asynchronously, so sampling the
    next batch overlaps the current update instead of waiting for it."""

    def __init__(self, configs: list[TrainConfig], rngs: list[random.Random], target: torch.Tensor) -> None:
        base = configs[0]
        self.digits, self.batch, self.cap, self.format = (base.digits, base.batch_size, base.max_cascade,
                                                          base.answer_format)
        streams: dict[int, int] = {}
        self.rngs: list[random.Random] = []
        self.member_stream = []
        for config, rng in zip(configs, rngs):
            if config.data_seed not in streams:
                streams[config.data_seed] = len(self.rngs)
                self.rngs.append(rng)
            self.member_stream.append(streams[config.data_seed])
        self.target = target
        self.pinned = target.device.type == "cuda"
        self.buffers = [torch.empty(target.shape, dtype=torch.long, pin_memory=self.pinned)
                        for _ in range(2 if self.pinned else 1)]
        self.events: list[torch.cuda.Event | None] = [None] * len(self.buffers)
        self.slot = 0

    def __call__(self) -> None:
        buffer, event = self.buffers[self.slot], self.events[self.slot]
        if event is not None:
            event.synchronize()
        batches = [encode_batch([sample_train(rng, self.digits, self.cap) for _ in range(self.batch)], self.format)
                   for rng in self.rngs]
        for member, stream in enumerate(self.member_stream):
            buffer[member].copy_(batches[stream])
        self.target.copy_(buffer, non_blocking=self.pinned)
        if self.pinned:
            event = torch.cuda.Event()
            event.record()
            self.events[self.slot] = event
        self.slot = (self.slot + 1) % len(self.buffers)


def train_group(configs: list[TrainConfig], outputs: list[Path], device: torch.device,
                log: Callable[[str], None] = print, *, precision: str = "fp32",
                compiled: bool = False) -> list[dict | None]:
    """Train every member at once; return each member's metrics, or None for a diverged member.

    A diverged member leaves failed.json, as in sweep(), while the others continue. Reported
    train_seconds are the group's divided by its size: the cost of one member."""
    check_group(configs)
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if len(outputs) != len(configs) or len(set(outputs)) != len(outputs):
        raise ValueError("Give one distinct output directory per member")
    base, members = configs[0], len(configs)
    if (base.cuda_graph or precision == "fp16" or compiled) and device.type != "cuda":
        raise ValueError("CUDA graphs, fp16 and compilation require a CUDA device")
    for output in outputs:
        if (output / "metrics.json").exists() or (output / "failed.json").exists():
            raise FileExistsError(f"{output} already holds a finished run")
    for output in outputs:
        output.mkdir(parents=True, exist_ok=True)
    validation = evaluation_set("validation", base.digits, base.eval_per_bucket)
    states = [initial_state(config, device) for config in configs]
    shadow = states[0][0]
    model = StackedTransformer([m for m, _ in states])
    parameters = sum(p.numel() for p in shadow.parameters())
    evaluate_at = {math.ceil(base.steps * i / base.evaluations) for i in range(1, base.evaluations + 1)}
    log(f"group of {members} ({precision}{', compiled' if compiled else ''}): {outputs[0].name} ... "
        f"parameters={parameters:,} steps={base.steps:,} block_applications={base.applications} device={device}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    setup_started = time.perf_counter()
    stepper = _StackedStep(model, configs, device, precision, compiled)
    feed = _Feed(configs, [rng for _, rng in states], stepper.sequences)
    synchronize(device)
    setup_seconds = time.perf_counter() - setup_started
    if base.cuda_graph:
        log(f"  CUDA graph ready: setup={setup_seconds:.3f}s; {members} stacked members")
    histories: list[list[dict]] = [[] for _ in configs]
    scores: list[dict] = [{} for _ in configs]
    alive = list(range(members))
    train_seconds, steps_since = 0.0, 0
    synchronize(device)
    started = time.perf_counter()
    for step in range(1, base.steps + 1):
        feed()
        stepper()
        steps_since += 1
        if step not in evaluate_at:
            continue
        synchronize(device)
        train_seconds += time.perf_counter() - started
        running, counted = stepper.running.tolist(), stepper.counted.tolist()
        stepper.running.zero_()
        stepper.counted.zero_()
        for member in list(alive):
            config, output = configs[member], outputs[member]
            mean_loss = running[member] / counted[member] if counted[member] else math.nan
            if not math.isfinite(mean_loss):
                reason = (f"Non-finite training loss by step {step}" if counted[member] == steps_since
                          else f"No finite fp16 update by step {step}")
                write_json(output / "failed.json", {"config": config.as_dict(), "error": reason,
                                                    "environment": environment(device)})
                log(f"  {output.name} diverged: {reason}")
                alive.remove(member)
                continue
            shadow.load_state_dict(model.member_state(member))
            scores[member] = score_buckets(shadow, validation, device, answer_format=config.answer_format)
            histories[member].append({
                "step": step,
                "block_steps": round(step * config.applications * config.length / config.plain_length),
                "lr": learning_rate(config, step), "train_loss": mean_loss,
                "train_seconds": train_seconds / members,
                "validation": {k: s["accuracy"] for k, s in scores[member]["buckets"].items()},
                **scores[member]["summary"]})
            if config.record_validation_outcomes:
                histories[member][-1]["outcomes"] = {k: s["outcomes"] for k, s in scores[member]["buckets"].items()}
            log(f"  step={step:>6} {output.name} loss={mean_loss:.4f} "
                f"natural={scores[member]['summary']['natural']:.3f} "
                + " ".join(f"c{k}={s['accuracy']:.2f}" for k, s in scores[member]["buckets"].items()))
        steps_since = 0
        if not alive:
            break
        synchronize(device)
        started = time.perf_counter()
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    skipped = (base.steps - stepper.optimizer.steps).tolist()
    scales = stepper.scale.tolist()
    results: list[dict | None] = [None] * members
    for member in alive:
        config, output = configs[member], outputs[member]
        shadow.load_state_dict(model.member_state(member))
        torch.save({"version": 1, "config": config.as_dict(), "model": shadow.state_dict()},
                   output / "checkpoint.pt")
        result = {
            "config": config.as_dict(), "steps": config.steps, "parameters": parameters,
            "block_applications": config.applications,
            "approx_training_flops": training_flops(config), "train_seconds": train_seconds / members,
            "peak_allocated_mib": peak, "history": histories[member], "validation": scores[member],
            "environment": environment(device), "sampled_examples": histories[member][-1]["step"] * config.batch_size,
            "checkpoint_sha256": hashlib.sha256((output / "checkpoint.pt").read_bytes()).hexdigest(),
            "ensemble": {"members": members, "member": member, "precision": precision, "compiled": compiled,
                         "group_train_seconds": train_seconds, "setup_seconds": setup_seconds,
                         "skipped_updates": int(skipped[member]), "final_loss_scale": scales[member],
                         "runs": [o.name for o in outputs]},
        }
        if config.cuda_graph:
            result["cuda_graph_setup_seconds"] = setup_seconds
        write_json(output / "metrics.json", result)
        results[member] = result
    return results
