"""Compute-optimal loop counts (IsoFLOP analysis) and the update gate for Experiment 11.

Plain-number functions, so the pre-registered rules in docs/protocol-11.md can be tested
without training.
"""

from collections import defaultdict
from itertools import combinations
import math
from typing import Sequence

import numpy as np

EXPONENTS = np.round(np.arange(0.05, 3.0001, 0.05), 2)
SUBSETS = [list(s) for size in (1, 2, 3) for s in combinations(range(3), size)]


def quadratic_optimum(xs: Sequence[float], ys: Sequence[float],
                      minimize: bool = True) -> tuple[float, bool]:
    """x at the best point of a least-squares parabola through (xs, ys), and whether that is
    an interior vertex.

    Fewer than three points, a parabola opening the wrong way, or a vertex outside the
    sampled range falls back to the best observed x (ties go to the smaller x)."""
    sign = 1.0 if minimize else -1.0
    values = [sign * y for y in ys]
    if len(xs) >= 3:
        c, b, _ = np.polyfit(xs, values, 2)
        if c > 0:
            vertex = -b / (2 * c)
            if min(xs) <= vertex <= max(xs):
                return float(vertex), True
    best = min(range(len(xs)), key=lambda i: (values[i], xs[i]))
    return float(xs[best]), False


def optimal_loops(values: dict[tuple[int, int], float],
                  minimize: bool = True) -> dict[int, tuple[float, bool]]:
    """values[(loops, budget)] -> {budget: (optimal loops, interior)}, fitting in log2(loops)."""
    result = {}
    for budget in sorted({b for _, b in values}):
        loops = sorted(count for count, b in values if b == budget)
        x, interior = quadratic_optimum([math.log2(count) for count in loops],
                                        [values[(count, budget)] for count in loops], minimize)
        result[budget] = (2.0 ** x, interior)
    return result


def log_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Least-squares slope of log2(y) on log2(x): the power-law exponent."""
    slope, _ = np.polyfit(np.log2(xs), np.log2(ys), 1)
    return float(slope)


def decide_h16(pooled: dict[int, float], per_seed: list[dict[int, float]]) -> dict:
    """Pre-registered H16 rule on optimal loop counts by budget (docs/protocol-11.md)."""
    budgets = sorted(pooled)
    slope = log_slope(budgets, [pooled[b] for b in budgets])
    seed_slopes = [log_slope(budgets, [seed[b] for b in budgets]) for seed in per_seed]
    ratio = pooled[budgets[-1]] / pooled[budgets[0]]
    if slope > 0 and all(s > 0 for s in seed_slopes) and ratio >= 2:
        verdict = "supported"
    elif slope < 0 and all(s < 0 for s in seed_slopes) and ratio <= 0.5:
        verdict = "optimal loops shrink with compute"
    else:
        verdict = "not supported"
    return {"slope": slope, "seed_slopes": seed_slopes, "ratio": ratio, "verdict": verdict}


def stump(values: Sequence[float], labels: Sequence[bool]) -> tuple[int, float]:
    """Fewest errors of the rule "learned iff value >= t" over every threshold t."""
    thresholds = sorted(set(values)) + [math.inf]
    return min(((sum((v >= t) != bool(y) for v, y in zip(values, labels)), t)
                for t in thresholds), key=lambda pair: pair[0])


def decide_h17(runs: list[dict]) -> dict:
    """Pre-registered H17 rule: do updates or block-steps better separate learned runs?

    Each learning rate gets its own threshold; errors are summed over rates."""
    by_rate: dict[float, list[dict]] = defaultdict(list)
    for run in runs:
        by_rate[run["lr"]].append(run)
    detail, errors = {}, {"updates": 0, "block_steps": 0}
    for rate, group in sorted(by_rate.items()):
        labels = [run["learned"] for run in group]
        detail[rate] = {}
        for key in errors:
            count, threshold = stump([run[key] for run in group], labels)
            errors[key] += count
            detail[rate][key] = {"errors": count, "threshold": threshold, "runs": len(group)}
    total = len(runs)
    if errors["updates"] < errors["block_steps"] and 1 - errors["updates"] / total >= 0.9:
        verdict = "supported"
    elif errors["block_steps"] < errors["updates"] and 1 - errors["block_steps"] / total >= 0.9:
        verdict = "compute gates learning"
    else:
        verdict = "not supported"
    return {"errors": errors, "runs": total, "by_rate": detail, "verdict": verdict}


def fit_separable(updates: Sequence[float], loops: Sequence[float],
                  losses: Sequence[float]) -> dict:
    """Fit loss = E + A (U/u0)^-alpha + B L^-beta with E, A, B >= 0 (exploratory).

    Grid over (alpha, beta); for each pair, non-negative coefficients come from relative-error
    least squares over every subset of terms, and the pair with the smallest squared error in
    log loss wins. u0 is the geometric mean of the updates, for conditioning only."""
    u = np.asarray(updates, float)
    count = np.asarray(loops, float)
    y = np.asarray(losses, float)
    u0 = float(np.exp(np.mean(np.log(u))))
    target = np.log(y)
    best: dict | None = None
    for alpha in EXPONENTS:
        update_term = (u / u0) ** -alpha
        for beta in EXPONENTS:
            columns = np.stack([np.ones_like(u), update_term, count ** -beta], axis=1)
            for subset in SUBSETS:
                design = columns[:, subset] / y[:, None]
                coefficients = np.linalg.lstsq(design, np.ones_like(y), rcond=None)[0]
                if np.any(coefficients < 0):
                    continue
                full = np.zeros(3)
                full[subset] = coefficients
                prediction = columns @ full
                if np.any(prediction <= 0):
                    continue
                error = float(np.sum((np.log(prediction) - target) ** 2))
                if best is None or error < best["sse"]:
                    best = {"E": float(full[0]), "A": float(full[1]), "B": float(full[2]),
                            "alpha": float(alpha), "beta": float(beta), "u0": u0, "sse": error}
    if best is None:
        raise ValueError("No non-negative separable fit")
    best["rms_log_error"] = math.sqrt(best["sse"] / len(y))
    best["exponent"] = (best["alpha"] / (best["alpha"] + best["beta"])
                        if best["A"] > 0 and best["B"] > 0 else None)
    return best


def predict_separable(fit: dict, updates: Sequence[float], loops: Sequence[float]) -> np.ndarray:
    u = np.asarray(updates, float)
    count = np.asarray(loops, float)
    return fit["E"] + fit["A"] * (u / fit["u0"]) ** -fit["alpha"] + fit["B"] * count ** -fit["beta"]


def separable_optimal_loops(fit: dict, block_steps: float, blocks: int = 2) -> float:
    """Loop count minimizing the fitted loss when updates x blocks x loops is fixed."""
    if fit["A"] == 0:
        return math.inf
    if fit["B"] == 0:
        return 0.0
    alpha, beta = fit["alpha"], fit["beta"]
    scale = (block_steps / blocks) / fit["u0"]
    return (beta * fit["B"] * scale ** alpha / (alpha * fit["A"])) ** (1 / (alpha + beta))
