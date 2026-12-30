"""Fixed-length pointer chasing. A permutation, not a query, owns its data split."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import random
import statistics

import torch
from torch.nn import functional as F

from loopbudget.data import IGNORE, EVAL_SPLITS
from loopbudget.model import CONTEXT, LoopedTransformer


NODES = 32
HOPS = (1, 2, 4, 8, 16)
FORMATS = ("pointer", "trace")
VOCAB_SIZE = NODES + len(HOPS)
PROMPT = NODES + 2


@dataclass(frozen=True, slots=True)
class Task:
    """`name` seeds held-out samples; every version shares the v1 map split for equal node counts."""
    nodes: int
    hops: tuple[int, ...]
    name: str

    @property
    def vocab_size(self) -> int:
        return self.nodes + len(self.hops)

    @property
    def prompt(self) -> int:
        return self.nodes + 2


V1 = Task(NODES, HOPS, "pointer-v1")


def task(nodes: int = NODES, max_hop: int = 0) -> Task:
    """Version 2 asks every integer hop count; zero keeps the original power-of-two queries."""
    if not max_hop:
        if nodes != NODES:
            raise ValueError("The original pointer task has 32 nodes")
        return V1
    if not 4 <= nodes <= CONTEXT - 2 or not 2 <= max_hop <= nodes // 2:
        raise ValueError("Use 4-62 nodes and 2 <= max hop <= nodes / 2")
    return Task(nodes, tuple(range(1, max_hop + 1)), f"pointer-v2-n{nodes}-k{max_hop}")


@dataclass(frozen=True, slots=True)
class Walk:
    successors: tuple[int, ...]
    start: int
    hops: int

    def prompt(self, spec: Task = V1) -> list[int]:
        return [*self.successors, self.start, spec.nodes + spec.hops.index(self.hops)]

    def path(self) -> list[int]:
        node, path = self.start, []
        for _ in range(self.hops):
            node = self.successors[node]
            path.append(node)
        return path


def split_of(successors: tuple[int, ...]) -> str:
    key = hashlib.sha256(b"pointer-v1:" + bytes(successors)).digest()
    bucket = int.from_bytes(key[:8], "big") % 10
    return "validation" if bucket == 0 else "test" if bucket == 1 else "train"


def sample(rng: random.Random, split: str = "train", hops: int | None = None, spec: Task = V1,
           max_hop: int | None = None) -> Walk:
    """`max_hop` restricts the uniform hop draw (a curriculum); it consumes the same random calls."""
    allowed = spec.hops if max_hop is None else tuple(h for h in spec.hops if h <= max_hop)
    if split not in ("train", *EVAL_SPLITS) or (hops is not None and hops not in spec.hops) or not allowed:
        raise ValueError("Invalid pointer split or hop count")
    # One cycle prevents self-loops and shorter cycles from solving a long query.
    while True:
        order = list(range(spec.nodes))
        rng.shuffle(order)
        table = [0] * spec.nodes
        for i, node in enumerate(order):
            table[order[i - 1]] = node
        successors = tuple(table)
        if split_of(successors) == split:
            return Walk(successors, rng.randrange(spec.nodes), hops if hops is not None else rng.choice(allowed))


FRONTIER_TARGET = 0.9
PROBE_SIZE = 128


@lru_cache(maxsize=64)
def probe(spec: Task, hops: int) -> tuple[Walk, ...]:
    """Fixed training-split walks that decide the curriculum, never validation or test data."""
    rng = random.Random(f"{spec.name}:probe:{hops}")
    return tuple(sample(rng, "train", hops, spec) for _ in range(PROBE_SIZE))


@lru_cache(maxsize=4)
def evaluation(split: str, size: int, seed: int, spec: Task = V1) -> dict[int, tuple[Walk, ...]]:
    if split not in EVAL_SPLITS or size <= 0:
        raise ValueError("Expected a positive validation or test sample")
    rng = random.Random(f"{spec.name}:{split}:{seed}")
    seen = set()
    buckets = {}
    for hops in spec.hops:
        rows = []
        while len(rows) < size:
            walk = sample(rng, split, hops, spec)
            if walk.successors not in seen:
                seen.add(walk.successors)
                rows.append(walk)
        buckets[hops] = tuple(rows)
    return buckets


def length(trace: bool, spec: Task = V1) -> int:
    return spec.prompt + (max(spec.hops) - 1 if trace else 0)


def tensors(walks: list[Walk] | tuple[Walk, ...], device: torch.device,
            trace: bool, spec: Task = V1) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = [], []
    for walk in walks:
        path = walk.path()
        output = path if trace else path[-1:]
        pad = length(trace, spec) - spec.prompt - len(output) + 1
        inputs.append(walk.prompt(spec) + output[:-1] + [0] * pad)
        targets.append([IGNORE] * (spec.prompt - 1) + output + [IGNORE] * pad)
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)


@torch.no_grad()
def score(model: LoopedTransformer, buckets: dict[int, tuple[Walk, ...]], device: torch.device,
          trace: bool, loops: int | None = None, spec: Task = V1) -> dict:
    """Compare final nodes, never feeding correct intermediate nodes at evaluation."""
    model.eval()
    scores = {}
    for hops, walks in buckets.items():
        tokens = torch.tensor([w.prompt(spec) for w in walks], device=device)
        for _ in range(hops if trace else 1):
            predicted = model(tokens, loops)[:, -1].argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, predicted), dim=1)
        answers = tokens[:, -1].tolist()
        correct = [a == w.path()[-1] for a, w in zip(answers, walks, strict=True)]
        scores[str(hops)] = {"n": len(walks), "correct": sum(correct), "accuracy": sum(correct) / len(walks),
                             "outcomes": "".join("1" if ok else "0" for ok in correct)}
    macro = statistics.mean(row["accuracy"] for row in scores.values())
    return {"buckets": scores, "summary": {"natural": macro, "macro": macro}}


@torch.no_grad()
def losses(model: LoopedTransformer, buckets: dict[int, tuple[Walk, ...]], device: torch.device,
           trace: bool, spec: Task = V1) -> dict[str, float]:
    """Diagnostic teacher-forced loss; trace and direct output costs are not interchangeable."""
    model.eval()
    result = {}
    for hops, walks in buckets.items():
        x, y = tensors(walks, device, trace, spec)
        result[str(hops)] = F.cross_entropy(model(x).transpose(1, 2), y, ignore_index=IGNORE).item()
    return result
