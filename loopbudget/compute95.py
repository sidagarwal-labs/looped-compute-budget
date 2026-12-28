"""Training compute at the first observed 95% exact-match validation checkpoint."""

from functools import lru_cache
import math

from loopbudget.data import evaluation_set
from loopbudget.train import TrainConfig


@lru_cache(maxsize=6)
def _traversed(digits: int, size: int) -> dict[str, tuple[int, ...]]:
    buckets = evaluation_set("validation", digits, size)
    return {str(k): tuple(i for i, problem in enumerate(buckets[k]) if problem.ripple == k)
            for k in range(2, digits)}


def crossings(blocks: list[int], correct: list[int], size: int) -> tuple[int | None, int | None]:
    """First hit and first of two consecutive hits. Never impute the budget for missing hits."""
    if not blocks or size <= 0 or len(blocks) != len(correct) or any(not 0 <= c <= size for c in correct):
        raise ValueError("Invalid checkpoint counts")
    hits = [20 * c >= 19 * size for c in correct]
    first = next((b for b, hit in zip(blocks, hits) if hit), None)
    repeated = next((blocks[i] for i in range(len(hits) - 1) if hits[i] and hits[i + 1]), None)
    return first, repeated


def profile(config: TrainConfig, record: dict) -> dict[str, dict]:
    """Use exact counts, not rounded pipeline logs or repeated test-set evaluations."""
    history = record["history"]
    steps = [math.ceil(config.steps * i / config.evaluations) for i in range(1, config.evaluations + 1)]
    blocks = [step * config.applications for step in steps]
    if (config.answer_format != "plain" or config.stop_accuracy is not None
            or [h["step"] for h in history] != steps or [h["block_steps"] for h in history] != blocks):
        raise ValueError("Missing or inconsistent compute checkpoints")
    size = config.eval_per_bucket
    active = _traversed(config.digits, size) if config.record_validation_outcomes else None
    result = {}
    for k in range(2, config.digits):
        key = str(k)
        values = [h["validation"][key] for h in history]
        if not all(math.isfinite(v) and 0 <= v <= 1 and round(v * size) / size == v for v in values):
            raise ValueError("Invalid cascade accuracy in checkpoint history")
        counts = [round(v * size) for v in values]
        if counts[-1] != record["validation"]["buckets"][key]["correct"]:
            raise ValueError("Last checkpoint disagrees with validation")
        first, repeated = crossings(blocks, counts, size)
        result[key] = {"cascade_first": first, "cascade_repeat": repeated}
        if active is not None:
            # A sum-to-nine run need not carry. Keep only examples where it actually does.
            indices = active[key]
            traversed = []
            for h, count in zip(history, counts):
                bits = h["outcomes"][key]
                if len(bits) != size or set(bits) - {"0", "1"} or bits.count("1") != count:
                    raise ValueError("Checkpoint outcomes disagree with cascade accuracy")
                traversed.append(sum(bits[i] == "1" for i in indices))
            if history[-1]["outcomes"][key] != record["validation"]["buckets"][key]["outcomes"]:
                raise ValueError("Last checkpoint outcomes disagree with validation")
            first, repeated = crossings(blocks, traversed, len(indices))
            result[key].update(ripple_n=len(indices), ripple_first=first, ripple_repeat=repeated)
    return result


def median_hit(hits: list[int | None]) -> int | None:
    """Five paired seeds with a common cap: the third hit or a right-censored median."""
    if len(hits) != 5:
        raise ValueError("Expected all five confirmation seeds")
    reached = sorted(value for value in hits if value is not None)
    return reached[2] if len(reached) >= 3 else None


def compare(digits: int, arms: list[dict[int, dict]], seeds: list[int]) -> dict:
    """H20: does the relative saving increase from two carried columns to d-2?"""
    reference, candidate = arms
    wins = losses = eligible = 0
    for seed in seeds:
        a, b = reference[seed], candidate[seed]
        if min(a["validation_c0"], b["validation_c0"]) < 90:
            continue
        gains = []
        for key in ("2", str(digits - 2)):
            left, right = a["c95"][key], b["c95"][key]
            if left["ripple_n"] != right["ripple_n"]:
                raise ValueError("Mismatched carry samples")
            x, y = left["ripple_repeat"], right["ripple_repeat"]
            if x is None or y is None:
                break
            # Both arms have the same block-step cap, but slightly different FLOPs per block-step.
            ca, cb = x * a["estimated_flops"], y * b["estimated_flops"]
            gains.append(100 * (ca - cb) / max(ca, cb))
        if len(gains) == 2:
            short, long = gains
            eligible += 1
            wins += long >= 10 and long - short >= 5
            losses += long <= -10 and long - short <= -5
    return {"eligible": eligible, "candidate": wins, "reference": losses}


def table(plan: dict, tests: list[dict]) -> list[str]:
    """Display paired profiles without pooling widths, lengths, seeds or sampling regimes."""
    arms = plan["arms"]
    lines = ["", "C95: median estimated training TFLOPs (seeds reaching / 5). "
             "Repeat requires two consecutive checks; `>` means the median was not reached.",
             "", "| Carry length (active n) | Passes | Active C95 | Active repeat | All possible C95 |",
             "| --- | --- | --- | --- | --- |"]
    for k in plan["primary_cascades"]:
        for name, arm in arms.items():
            rows = [t["c95"][str(k)] for t in tests if t["arm"] == name]
            cap = arm["flops"] / 1e12
            cells = []
            for metric in ("ripple_first", "ripple_repeat", "cascade_first"):
                hits = [row[metric] for row in rows]
                median = median_hit(hits)
                value = f">{cap:.1f}" if median is None else f"{cap * median / arm['config']['budget']:.1f}"
                cells.append(f"{value} ({sum(h is not None for h in hits)}/5)")
            lines.append(f"| {k} ({rows[0]['ripple_n']}) | {arm['config']['loops']} | " + " | ".join(cells) + " |")
    return lines
