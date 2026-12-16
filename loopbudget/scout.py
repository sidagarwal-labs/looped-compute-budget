"""Cheap validation previews and score-preserving rate elimination for future studies."""

import math
import statistics
from typing import Callable


def scale_endpoints(cells: list[dict]) -> list[str]:
    """Keep the online control and one measured maximum on each individual scaling axis."""
    axes = ("width", "blocks", "loops", "digits", "train_pool_size", "example_draws")
    chosen = {"baseline"}
    for axis in axes:
        chosen.add(max(cells, key=lambda c: c[axis])["cell"])
    return [c["cell"] for c in cells if c["cell"] in chosen]


def prefix_scores(point: dict, digits: int) -> tuple[float, float]:
    scores = point["validation"]
    return (100 * statistics.mean(scores[str(k)] for k in range(2, digits)),
            100 * scores["0"])


def best_prefix(scores: dict[tuple[float, int], tuple[float, float]],
                rates: list[float], seeds: list[int]) -> dict:
    """Compare rates on the same seeds. A cold start is not a failed configuration."""
    if (not rates or not seeds or len(set(rates)) != len(rates) or len(set(seeds)) != len(seeds)
            or set(scores) != {(r, s) for r in rates for s in seeds}):
        raise ValueError("A screen requires every rate on the same seeds")
    if any(not 0 <= v <= 100 for pair in scores.values() for v in pair):
        raise ValueError("Expected finite percentage scores")
    means = {r: statistics.mean(scores[r, s][0] for s in seeds) for r in rates}
    rate = min(rates, key=lambda r: (-means[r], r))
    return {"lr": rate, "validation_hard_pct": means[rate],
            "learned": sum(scores[rate, s][1] >= 90 for s in seeds)}


def bounded_rate(grid: list[float], edge: dict[float, float], seeds: list[int],
                 score: Callable[[float, int], float], *, loss: bool) -> tuple[float, float]:
    """Minimize nonnegative loss or maximize accuracy in percent, with one edge extension.

    The callback runs a *full* validation trial. Skip remaining seeds only if even
    perfect scores cannot tie the current leader. Never use early checkpoint scores here.
    """
    if not grid or not seeds or len(set(seeds)) != len(seeds) or len(set(grid)) != len(grid):
        raise ValueError("Use nonempty grids with distinct rates and seeds")
    if any(not math.isfinite(r) or r <= 0 for r in [*grid, *edge.values()]):
        raise ValueError("Expected finite positive candidate rates")
    if any(min(grid) <= r <= max(grid) for r in edge.values()):
        raise ValueError("An extension must be outside the initial grid")

    def evaluate(rate: float, seed: int) -> float:
        value = score(rate, seed)
        if not math.isfinite(value) or value < 0 or (not loss and value > 100):
            raise ValueError("Invalid validation score for this objective")
        return value

    first = {rate: evaluate(rate, seeds[0]) for rate in grid}
    sign = 1 if loss else -1
    completed: dict[float, float] = {}

    def finish(rate: float, initial: float) -> None:
        values = [initial]
        for seed in seeds[1:]:
            optimistic = statistics.mean(values + [0.0 if loss else 100.0] * (len(seeds) - len(values)))
            if completed and sign * optimistic > min(sign * v for v in completed.values()):
                return
            values.append(evaluate(rate, seed))
        completed[rate] = statistics.mean(values)

    def winner() -> float:
        return min(completed, key=lambda r: (sign * completed[r], r))

    for rate in sorted(first, key=lambda r: (sign * first[r], r)):
        finish(rate, first[rate])
    extension = edge.get(winner())
    if extension is not None:
        finish(extension, evaluate(extension, seeds[0]))
    selected = winner()
    return selected, completed[selected]
