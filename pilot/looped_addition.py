"""A small, answer-only addition experiment; no pretrained model or paid API."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
from torch import nn
from torch.nn import functional as F


VOCAB = "0123456789+=~_"
EOS = VOCAB.index("~")
PAD = VOCAB.index("_")
IGNORE = -100
CONTEXT = 64


@dataclass(frozen=True)
class Config:
    architecture: str = "looped"
    width: int = 128
    heads: int = 4
    blocks: int = 2
    loops: int = 3
    digits: int = 2
    train_size: int = 2048
    eval_size: int = 128
    batch_size: int = 64
    seed: int = 42
    data_seed: int = 2026
    lr: float = 0.0003
    amp: bool = False

    def __post_init__(self) -> None:
        if self.architecture not in ("dense", "looped"):
            raise ValueError("architecture must be dense or looped")
        if min(self.width, self.heads, self.blocks, self.loops) < 1:
            raise ValueError("Model dimensions and loop count must be positive")
        if self.width % self.heads or self.width % 2:
            raise ValueError("width must be even and divisible by heads")
        if self.architecture == "dense" and self.loops != 1:
            raise ValueError("A dense model runs each block once: use --loops 1")
        if self.digits not in (1, 2, 3):
            raise ValueError("This pilot supports 1, 2, or 3 training digits")
        if min(self.train_size, self.eval_size, self.batch_size) < 1:
            raise ValueError("Dataset and batch sizes must be positive")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("lr must be finite and positive")


@dataclass(frozen=True)
class Example:
    a: int
    b: int
    digits: int

    @property
    def prompt(self) -> str:
        return f"{self.a:0{self.digits}d}+{self.b:0{self.digits}d}="

    @property
    def answer(self) -> str:
        return str(self.a + self.b) + "~"

    @property
    def key(self) -> tuple[int, int]:
        return min(self.a, self.b), max(self.a, self.b)


def partition(a: int, b: int) -> str:
    # Swapping operands must not move an equivalent problem into another split.
    key = f"{min(a, b)}:{max(a, b)}".encode("ascii")
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 10
    return "validation" if bucket == 0 else "test" if bucket == 1 else "train"


def examples(split: str, count: int, digits: int, seed: int) -> list[Example]:
    if split not in ("train", "validation", "test", "longer"):
        raise ValueError(f"Unknown split: {split}")
    if count < 1 or digits not in (1, 2, 3):
        raise ValueError("Use a positive sample count and 1-3 training digits")
    low, high = (10**digits, 10 ** (digits + 1)) if split == "longer" else (0, 10**digits)
    if count > (high - low) * (high - low + 1) // 2:
        raise ValueError("Requested more unique operand pairs than exist")
    rng = random.Random(seed)
    result: list[Example] = []
    seen: set[tuple[int, int]] = set()
    for _ in range(10000 + 100 * count):
        item = Example(rng.randrange(low, high), rng.randrange(low, high),
                       digits + (split == "longer"))
        if item.key in seen or (split != "longer" and partition(item.a, item.b) != split):
            continue
        seen.add(item.key)
        result.append(item)
        if len(result) == count:
            return result
    raise ValueError(f"Cannot fill {split} with {count} unique pairs; reduce sample count")


def encode(text: str) -> list[int]:
    return [VOCAB.index(char) for char in text]


def batch(items: list[Example], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    sequences = [encode(item.prompt + item.answer) for item in items]
    length = max(map(len, sequences)) - 1
    inputs = torch.full((len(items), length), PAD, dtype=torch.long)
    targets = torch.full_like(inputs, IGNORE)
    for row, (item, sequence) in enumerate(zip(items, sequences)):
        inputs[row, :len(sequence) - 1] = torch.tensor(sequence[:-1])
        targets[row, len(item.prompt) - 1:len(sequence) - 1] = torch.tensor(
            sequence[len(item.prompt):]
        )
    return inputs.to(device), targets.to(device)


def has_carry(item: Example) -> bool:
    a, b = item.a, item.b
    while a or b:
        if a % 10 + b % 10 >= 10:
            return True
        a, b = a // 10, b // 10
    return False


class Block(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        n, length, width = hidden.shape
        q, k, v = self.qkv(self.norm1(hidden)).chunk(3, dim=-1)
        q, k, v = [
            value.reshape(n, length, self.heads, width // self.heads).transpose(1, 2)
            for value in (q, k, v)
        ]
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().reshape(n, length, width)
        hidden = hidden + self.projection(attended)
        return hidden + self.mlp(self.norm2(hidden))


class AdditionModel(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(len(VOCAB), config.width)
        self.blocks = nn.ModuleList(
            Block(config.width, config.heads) for _ in range(config.blocks)
        )
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, len(VOCAB))
        # Fixed positions avoid untrained position embeddings on longer test inputs.
        positions = torch.arange(CONTEXT).float().unsqueeze(1)
        rates = torch.exp(torch.arange(0, config.width, 2).float()
                          * (-math.log(10000.0) / config.width))
        positional = torch.zeros(CONTEXT, config.width)
        positional[:, 0::2] = torch.sin(positions * rates)
        positional[:, 1::2] = torch.cos(positions * rates)
        self.register_buffer("positional", positional)

    def forward(self, tokens: torch.Tensor, loops: int | None = None) -> torch.Tensor:
        repeats = self.config.loops if loops is None else loops
        if repeats < 1 or (self.config.architecture == "dense" and repeats != 1):
            raise ValueError("Only looped models can use multiple positive iterations")
        if tokens.shape[1] > CONTEXT:
            raise ValueError(f"Sequence exceeds context limit {CONTEXT}")
        hidden = self.embedding(tokens) + self.positional[:tokens.shape[1]]
        for _ in range(repeats):
            for block in self.blocks:
                hidden = block(hidden)
        return self.head(self.norm(hidden))


def loss_for(model: AdditionModel, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(model(inputs).reshape(-1, len(VOCAB)), targets.reshape(-1),
                           ignore_index=IGNORE)


@torch.no_grad()
def generate(model: AdditionModel, items: list[Example], device: torch.device,
             loops: int | None = None) -> list[str]:
    model.eval()
    tokens = torch.tensor([encode(item.prompt) for item in items], device=device)
    start = tokens.shape[1]
    finished = torch.zeros(len(items), dtype=torch.bool, device=device)
    for _ in range(items[0].digits + 2):
        next_token = model(tokens, loops)[:, -1].argmax(dim=-1)
        next_token = torch.where(finished, PAD, next_token)
        tokens = torch.cat((tokens, next_token[:, None]), dim=1)
        finished |= next_token == EOS
        if finished.all():
            break
    answers = []
    for row in tokens[:, start:].cpu().tolist():
        if EOS in row:
            row = row[:row.index(EOS) + 1]
        answers.append("".join(VOCAB[token] for token in row))
    return answers


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def evaluate(model: AdditionModel, items: list[Example], device: torch.device,
             batch_size: int, loops: int | None = None) -> dict:
    model.eval()
    generate(model, items[:batch_size], device, loops)
    synchronize(device)
    start = time.perf_counter()
    answers = []
    for offset in range(0, len(items), batch_size):
        answers.extend(generate(model, items[offset:offset + batch_size], device, loops))
    synchronize(device)
    elapsed = time.perf_counter() - start
    correct = [answer == item.answer for answer, item in zip(answers, items)]
    carries = [has_carry(item) for item in items]
    carry_n = sum(carries)
    return {
        "n": len(items), "correct": sum(correct), "accuracy": sum(correct) / len(items),
        "carry_n": carry_n,
        "carry_accuracy": sum(ok and carry for ok, carry in zip(correct, carries)) / carry_n
        if carry_n else None,
        "generation_seconds": elapsed,
        "batched_ms_per_example": elapsed * 1000 / len(items),
        "mean_generated_tokens": sum(map(len, answers)) / len(items),
        "samples": [
            {"prompt": item.prompt, "expected": item.answer, "generated": answer, "correct": ok}
            for item, answer, ok in list(zip(items, answers, correct))[:8]
        ],
    }


def save_checkpoint(path: Path, model: AdditionModel, optimizer: torch.optim.Optimizer,
                    scaler: torch.amp.GradScaler, sampler: torch.Generator,
                    step: int, history: list[dict], skipped_updates: int) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "version": 1, "config": asdict(model.config), "step": step, "history": history,
        "skipped_updates": skipped_updates,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "sampler": sampler.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
    }, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    return checkpoint


def resolve_device(name: str, amp: bool) -> torch.device:
    device = torch.device("cuda" if name == "auto" and torch.cuda.is_available()
                          else "cpu" if name == "auto" else name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; check the PyTorch build/driver")
    if amp and device.type != "cuda":
        raise ValueError("--amp uses CUDA FP16; omit it for CPU runs")
    return device


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(config: Config, output: Path, steps: int, eval_every: int,
          device: torch.device, resume: bool = False) -> dict:
    if steps < 1 or eval_every < 1:
        raise ValueError("steps and eval-every must be positive")
    checkpoint = load_checkpoint(output / "checkpoint.pt") if resume else None
    if checkpoint and (checkpoint["config"] != asdict(config) or steps <= checkpoint["step"]):
        raise ValueError("Resume must keep the config and increase the total step count")
    if not resume and output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty; use a new directory or the resume command")
    training = examples("train", config.train_size, config.digits, config.data_seed)
    validation = examples("validation", config.eval_size, config.digits, config.data_seed)
    torch.manual_seed(config.seed)
    model = AdditionModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp)
    sampler = torch.Generator().manual_seed(config.seed + 1)
    history: list[dict] = []
    start_step = 0
    skipped_updates = 0
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        sampler.set_state(checkpoint["sampler"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        history, start_step = checkpoint["history"], checkpoint["step"]
        skipped_updates = checkpoint["skipped_updates"]
    output.mkdir(parents=True, exist_ok=True)
    parameters = sum(p.numel() for p in model.parameters())
    print(f"device={device} parameters={parameters:,} "
          f"block_applications={config.blocks * config.loops} amp={config.amp}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    started = time.perf_counter()
    for step in range(start_step + 1, steps + 1):
        model.train()
        indices = torch.randint(len(training), (config.batch_size,), generator=sampler).tolist()
        inputs, targets = batch([training[index] for index in indices], device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16) if config.amp else nullcontext():
            loss = loss_for(model, inputs, targets)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not config.amp)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skipped_updates += 1
            print(f"WARNING: FP16 gradient overflow at step={step}; optimizer update skipped, "
                  f"new_scale={scaler.get_scale()}", flush=True)
        if step % eval_every == 0 or step == steps:
            score = evaluate(model, validation, device, config.batch_size)
            history.append({"step": step, "train_loss": loss.item(),
                            "validation_accuracy": score["accuracy"]})
            save_checkpoint(output / "checkpoint.pt", model, optimizer, scaler, sampler,
                            step, history, skipped_updates)
            print(f"step={step} loss={loss.item():.4f} "
                  f"validation_exact={score['correct']}/{score['n']}", flush=True)
    synchronize(device)
    result = {
        "config": asdict(config), "steps": steps, "skipped_updates": skipped_updates,
        "parameters": parameters,
        "block_applications": config.blocks * config.loops, "history": history,
        "validation": score, "invocation_seconds": time.perf_counter() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda" else None,
        "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                        "cuda": torch.version.cuda, "device": str(device),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
    }
    write_json(output / "metrics.json", result)
    print(f"Saved checkpoint and metrics to {output}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--output", type=Path, required=True)
    for name in ("width", "heads", "blocks", "loops", "digits", "train_size",
                 "eval_size", "batch_size", "seed", "data_seed"):
        training.add_argument("--" + name.replace("_", "-"), type=int,
                              default=getattr(Config(), name))
    training.add_argument("--architecture", choices=["dense", "looped"], default="looped")
    training.add_argument("--lr", type=float, default=Config().lr)
    training.add_argument("--amp", action="store_true")
    resuming = commands.add_parser("resume")
    resuming.add_argument("--run", type=Path, required=True)
    for command in (training, resuming):
        command.add_argument("--steps", type=int, default=1000,
                             help="Total training steps, including before resume; AMP may skip updates")
        command.add_argument("--eval-every", type=int, default=100)
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--run", type=Path, required=True)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evaluation.add_argument("--loops", type=int, nargs="+")
    plotting = commands.add_parser("plot")
    plotting.add_argument("--runs", type=Path, nargs="+", required=True)
    plotting.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "train":
        config = Config(**{name: getattr(args, name) for name in Config.__dataclass_fields__})
        train(config, args.output, args.steps, args.eval_every, resolve_device(args.device, config.amp))
    elif args.command == "resume":
        config = Config(**load_checkpoint(args.run / "checkpoint.pt")["config"])
        train(config, args.run, args.steps, args.eval_every, resolve_device(args.device, config.amp),
              resume=True)
    elif args.command == "evaluate":
        if args.output.exists():
            raise ValueError(f"Refusing to overwrite {args.output}")
        checkpoint = load_checkpoint(args.run / "checkpoint.pt")
        config = Config(**checkpoint["config"])
        device = resolve_device(args.device, False)
        model = AdditionModel(config).to(device)
        model.load_state_dict(checkpoint["model"])
        report = {"config": asdict(config), "step": checkpoint["step"],
                  "precision": "float32", "results": {}}
        for loops in args.loops if args.loops is not None else [config.loops]:
            report["results"][str(loops)] = {
                split: evaluate(model, examples(split, config.eval_size, config.digits,
                                                config.data_seed), device, config.batch_size, loops)
                for split in ("test", "longer")
            }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, report)
        print(json.dumps(report, indent=2))
    else:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        for run in args.runs:
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            history = metrics["history"]
            steps = [row["step"] for row in history]
            axes[0].plot(steps, [row["train_loss"] for row in history], label=run.name)
            axes[1].plot(steps, [row["validation_accuracy"] for row in history], label=run.name)
        for axis, title in zip(axes, ("Training answer-token loss", "Validation exact-answer accuracy")):
            axis.set_title(title)
            axis.set_xlabel("Training steps")
            axis.legend()
            axis.grid(True)
        figure.tight_layout()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output)
        plt.close(figure)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
