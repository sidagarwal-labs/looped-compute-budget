"""H22: how the compute-optimal loop count scales with compute, task length and width.

Registered after Round 80. Each round is one IsoFLOP slice: whole-stack loop counts on two
stored blocks at one training-FLOP target, with validation-selected rates and fresh seeds.
The estimator is Experiment 11's: a quadratic in log2(loops) through the mean log held-out
hard loss. Lines that share a digit count share seeds, so their data streams are paired.
"""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import math
import statistics

import numpy as np
import torch

from loopbudget import isoflop
from loopbudget.model import LoopedTransformer
from loopbudget.train import TrainConfig, training_flops


POLICY = "loop-law-v1"
AFTER = 80
MAX_STARTS = 60
END = datetime(2027, 1, 31, 22, tzinfo=timezone.utc)
WINDOW = timedelta(hours=8)
QUANTUM = 640  # Divisible by every applied depth (2 blocks x up to 16 loops).
LOOPS = (1, 2, 4, 8)
SHIFTED = (2, 4, 8, 16)
SHIFT_AT = 4.0
# Line -> (digits, width, seed panel).
LINES = {"A": (8, 128, 100), "B": (12, 128, 101), "C": (16, 128, 102), "D": (8, 256, 100), "E": (8, 64, 100)}
HOLDOUT = {"F": (16, 256, 102), "G": (12, 64, 101)}
TARGETS = (1, 2, 4, 8)  # Tenths of a petaFLOP per training run.
# Breadth-first by compute. Width 64 at 0.8 PFLOPs would need about 9 GPU hours.
CORE = tuple((line, t) for t in TARGETS for line in LINES if (line, t) != ("E", 8)) + (("D", 16),)
HELD = (("F", 2), ("G", 1), ("F", 4), ("G", 2), ("F", 8), ("G", 4))
LADDER = CORE + HELD
RATES = {64: (0.001, 0.003, 0.006), 128: (0.001, 0.003, 0.006), 256: (0.0005, 0.0015, 0.003)}
# Experiment 11 (8 digits, width 128): L* = 3.49 at 8.14e14 FLOPs, exponent +0.483.
EXP11 = {"optimum": 3.49, "flops": 8.14e14, "exponent": 0.483}
MIN_SHIFT = 0.5  # log2 units: a factor of 1.41 in the optimal loop count.


def arm(loops: int) -> str:
    return f"loops-{loops}"


@lru_cache(maxsize=None)
def parameters(width: int) -> int:
    with torch.device("meta"):
        model = LoopedTransformer(width, 4, 2, 1, "whole")
    return sum(p.numel() for p in model.parameters())


def budget(digits: int, width: int, target: int) -> int:
    """Block-steps whose training FLOPs are nearest the target, in whole quanta."""
    reference = 1_000 * QUANTUM
    per = training_flops(TrainConfig(digits=digits, width=width, budget=reference)) / reference
    return max(QUANTUM, round(target * 1e14 / per / QUANTUM) * QUANTUM)


def title(q: dict) -> str:
    loops = "/".join(str(n) for n in q["loops"])
    held = ", held-out prediction" if "forecast" in q else ""
    return (f"{q['digits']}-digit addition, width {q['width']}, {q['target'] / 10:g} PFLOPs per run, "
            f"{loops} loops{held}")


def _scored(recent: list[dict]) -> list[dict]:
    return [r for r in recent if "optimal_loops" in r["outcome"]]


def _points(recent: list[dict], lines) -> list[dict]:
    return [{"c": math.log2(r["outcome"]["flops"] / 1e15), "d": math.log2(r["question"]["digits"] / 8),
             "n": math.log2(parameters(r["question"]["width"]) / parameters(128)),
             "l": math.log2(r["outcome"]["optimal_loops"])}
            for r in _scored(recent) if r["question"]["line"] in lines]


def _fit(points: list[dict], joint: bool) -> np.ndarray:
    columns = ("c", "d", "n") if joint else ("c",)
    x = np.array([[1.0, *(p[k] for k in columns)] for p in points])
    return np.linalg.lstsq(x, np.array([p["l"] for p in points]), rcond=None)[0]


def _predict(coef: np.ndarray, point: dict) -> float:
    values = [1.0, point["c"], point["d"], point["n"]][:len(coef)]
    return float(np.dot(coef, values))


def laws(recent: list[dict]) -> dict | None:
    """Joint and compute-only fits on the core lines only; None until the fit is identifiable."""
    points = _points(recent, LINES)
    if (len(points) < 6 or len({p["d"] for p in points}) < 2 or len({p["n"] for p in points}) < 2
            or len({p["c"] for p in points}) < 2):
        return None
    joint, compute = _fit(points, True), _fit(points, False)
    return {"joint": [float(v) for v in joint], "compute": [float(v) for v in compute], "points": len(points)}


def _question(line: str, target: int, recent: list[dict]) -> dict:
    digits, width, panel = (LINES | HOLDOUT)[line]
    prior = [r for r in _scored(recent) if r["question"]["line"] == line]
    window = SHIFTED if prior and prior[-1]["outcome"]["optimal_loops"] >= SHIFT_AT else LOOPS
    q = {"grid": "loop-law", "axis": "isoflop", "line": line, "digits": digits, "width": width,
         "target": target, "budget": budget(digits, width, target), "loops": list(window),
         "panel": panel, "batch": 64}
    if line in HOLDOUT:
        fits = laws(recent)
        forecast = None
        if fits is not None:
            flops = training_flops(TrainConfig(digits=digits, width=width, budget=q["budget"]))
            point = {"c": math.log2(flops / 1e15), "d": math.log2(digits / 8),
                     "n": math.log2(parameters(width) / parameters(128))}
            forecast = {"joint": 2 ** _predict(np.array(fits["joint"]), point),
                        "compute": 2 ** _predict(np.array(fits["compute"]), point), "points": fits["points"]}
        q["forecast"] = forecast
    return q


def next_question(history: list[dict]) -> tuple[dict | None, str]:
    if len(history) < AFTER:
        raise ValueError("The loop-law study starts after the closed Round 80")
    recent = history[AFTER:]
    if len(recent) + sum(r.get("extra_starts", 0) for r in recent) >= MAX_STARTS:
        return None, "Registered loop-law start limit reached. Stop for review."
    if len(recent) >= 2 and all(r["outcome"]["verdict"] == "cost-limited" for r in recent[-2:]):
        return None, "Two projected time overruns. Stop for resource review."
    for index, (line, target) in enumerate(LADDER, 1):
        if target not in _remaining(recent, line):
            continue
        q = _question(line, target, recent)
        why = f"IsoFLOP slice {index} of {len(LADDER)}: {title(q)}."
        if q["loops"][0] != LOOPS[0]:
            why += f" The previous slice on this line chose at least {SHIFT_AT:g} loops, so the window shifts up."
        if line in HOLDOUT:
            f = q["forecast"]
            why += (" No identifiable core fit; measured without a forecast." if f is None else
                    f" Frozen forecasts: joint law {f['joint']:.2f} loops, compute-only {f['compute']:.2f}.")
        return q, why
    return None, "All registered loop-law slices complete. Stop for review."


def design(q: dict, number: int, *, smoke: bool = False) -> dict:
    if q.get("grid") != "loop-law" or q["budget"] != budget(q["digits"], q["width"], q["target"]):
        raise ValueError("Unregistered loop-law design")
    arms = {}
    for loops in q["loops"]:
        config = TrainConfig(digits=q["digits"], width=q["width"], loops=loops, budget=q["budget"], cuda_graph=True)
        if smoke:
            config = replace(config, digits=3, width=16, heads=2, batch_size=4, budget=4 * QUANTUM // 10,
                             evaluations=2, eval_per_bucket=3, cuda_graph=False)
        with torch.device("meta"):
            model = LoopedTransformer(config.width, config.heads, config.blocks, config.loops,
                                      config.placement, config.vocab_size)
        arms[arm(loops)] = {"config": config.as_dict(), "rates": list(RATES[q["width"]]), "steps": config.steps,
                            "parameters": sum(p.numel() for p in model.parameters()),
                            "draws": config.steps * config.batch_size, "flops": training_flops(config)}
    costs = [a["flops"] for a in arms.values()]
    if not smoke and max(costs) / min(costs) > 1.025:
        raise ValueError("Unmatched training compute within an IsoFLOP slice")
    start = 10_000 + q["panel"] * 10
    return {"smoke": smoke, "arms": arms, "pilot_seeds": [start],
            "confirmation_seeds": [start + 2, start + 3, start + 4],
            "test_seed": 30_000_000 + q["panel"], "test_per_bucket": 4 if smoke else 400,
            "selection_metric": "validation_loss", "matched_flops": not smoke, "policy": POLICY,
            "task": "addition", "diverged_pilots": "exclude",
            "primary_cascades": list(range(2, 3 if smoke else q["digits"]))}


def outcome(q: dict, rows: list[dict], seeds: list[int]) -> dict:
    groups = {n: {r["seed"]: r for r in rows if r["arm"] == arm(n)} for n in q["loops"]}
    if len(rows) != len(q["loops"]) * len(seeds) or any(sorted(g) != seeds for g in groups.values()):
        raise ValueError("Missing or duplicate IsoFLOP confirmations")
    xs = [math.log2(n) for n in q["loops"]]

    def log_loss(row: dict) -> float:
        if not math.isfinite(row["test_loss"]) or row["test_loss"] < 0:
            raise ValueError("Invalid held-out loss")
        return math.log(max(row["test_loss"], 1e-12))

    pooled = [statistics.mean(log_loss(groups[n][s]) for s in seeds) for n in q["loops"]]
    x, interior = isoflop.quadratic_optimum(xs, pooled)
    seed_fits = [isoflop.quadratic_optimum(xs, [log_loss(groups[n][s]) for n in q["loops"]]) for s in seeds]
    verdict = ("interior" if interior else "lower edge" if x == xs[0] else "upper edge" if x == xs[-1]
               else "no interior fit")
    return {"verdict": verdict, "optimal_loops": 2 ** x, "interior": interior,
            "seed_optima": [2 ** v for v, _ in seed_fits], "seed_interior": [ok for _, ok in seed_fits],
            "flops": statistics.mean(r["estimated_flops"] for r in rows),
            "learned": [sum(g[s]["validation_c0"] >= 90 for s in seeds) for g in groups.values()],
            "means": [{"loops": n, "test_loss_geomean": math.exp(value),
                       **{k: statistics.mean(groups[n][s][k] for s in seeds)
                          for k in ("test_hard", "test_loss", "wall_seconds")}}
                      for n, value in zip(q["loops"], pooled, strict=True)]}


def _shift(recent: list[dict], high: str, low: str) -> dict | None:
    by = {line: {r["question"]["target"]: r["outcome"]["optimal_loops"]
                 for r in _scored(recent) if r["question"]["line"] == line} for line in (high, low)}
    shared = sorted(set(by[high]) & set(by[low]))
    if not shared:
        return None
    gaps = [math.log2(by[high][t]) - math.log2(by[low][t]) for t in shared]
    return {"targets": shared, "gaps": gaps, "mean": statistics.mean(gaps)}


def _remaining(recent: list[dict], line: str) -> list[int]:
    done = {(r["question"]["line"], r["question"]["target"]) for r in recent}
    # A projected overrun retires the larger slices of that line only.
    cap = min((r["question"]["target"] for r in recent if r["question"]["line"] == line
               and r["outcome"]["verdict"] == "cost-limited"), default=math.inf)
    return [t for name, t in LADDER if name == line and (name, t) not in done and t <= cap]


def _finished(recent: list[dict], lines) -> bool:
    """No registered slice remains on these lines, or the study has stopped."""
    return next_question([{}] * AFTER + recent)[0] is None or not any(_remaining(recent, k) for k in lines)


def _direction(recent: list[dict], pair: tuple[str, str], shift: dict | None, positive: str, negative: str) -> str:
    """Pre-registered: a mean shift of at least 0.5 in log2 with the same sign at 75% of shared levels.

    Scored once both lines are finished (or the study stops); at least two shared levels are required."""
    if not _finished(recent, pair):
        return "pending"
    if shift is None or len(shift["targets"]) < 2:
        return "unscored"
    need = math.ceil(0.75 * len(shift["gaps"]))
    if shift["mean"] >= MIN_SHIFT and sum(g > 0 for g in shift["gaps"]) >= need:
        return positive
    if shift["mean"] <= -MIN_SHIFT and sum(g < 0 for g in shift["gaps"]) >= need:
        return negative
    return "no reliable shift"


def forecast(recent: list[dict]) -> list[str]:
    """Pre-registered H22 decisions. Pilots never enter; edges count at their best observed loop count."""
    def fmt(shift: dict | None) -> str:
        if shift is None:
            return "No shared compute levels yet"
        levels = ", ".join(f"{t / 10:g}: {g:+.2f}" for t, g in zip(shift["targets"], shift["gaps"], strict=True))
        return f"Mean {shift['mean']:+.2f} log2 units ({levels})"

    lines = []
    a = sorted(((r["outcome"]["flops"], r) for r in _scored(recent) if r["question"]["line"] == "A"),
               key=lambda pair: pair[0])
    if len(a) >= 3:
        pooled = {round(f): r["outcome"]["optimal_loops"] for f, r in a}
        seeds = [{round(f): r["outcome"]["seed_optima"][i] for f, r in a} for i in range(3)]
        h16 = isoflop.decide_h16(pooled, seeds)
        errors = [abs(math.log2(r["outcome"]["optimal_loops"])
                      - math.log2(EXP11["optimum"] * (f / EXP11["flops"]) ** EXP11["exponent"])) for f, r in a]
        interim = "" if _finished(recent, ("A",)) else " (interim: line A has more slices)"
        lines.append(f"H22.1 replication (8 digits, width 128): **{h16['verdict']}**{interim}. Exponent "
                     f"{h16['slope']:+.3f} (Experiment 11: {EXP11['exponent']:+.3f}); seed exponents "
                     + ", ".join(f"{s:+.3f}" for s in h16["seed_slopes"])
                     + f". Mean absolute log2 error of the frozen Experiment 11 law: {statistics.mean(errors):.2f}.")
    else:
        lines.append(f"H22.1 replication: pending ({len(a)} of 3 required compute levels).")
    length = _shift(recent, "C", "A")
    status = _direction(recent, ("C", "A"), length, "supported: longer additions need more loops",
                        "opposite: longer additions need fewer loops")
    lines.append(f"H22.2 task length (16 vs. 8 digits, width 128): **{status}**. {fmt(length)}.")
    width = _shift(recent, "D", "E")
    status = _direction(recent, ("D", "E"), width, "opposite: wider models need more loops",
                        "supported: parameters substitute for loops")
    lines.append(f"H22.3 width (256 vs. 64, 8 digits): **{status}**. {fmt(width)}.")
    held = [r for r in _scored(recent) if r["question"]["line"] in HOLDOUT and r["question"].get("forecast")]
    fits = laws(recent)
    if fits:
        b, c, e = fits["joint"][1:]
        lines.append(f"H22.4 joint law on {fits['points']} core slices: log2 L* = {fits['joint'][0]:+.2f} "
                     f"{b:+.3f} log2(C/1 PF) {c:+.3f} log2(digits/8) {e:+.3f} log2(N/N128). "
                     f"Compute only: exponent {fits['compute'][1]:+.3f}.")
    if held:
        wins = 0
        for r in held:
            f, actual = r["question"]["forecast"], math.log2(r["outcome"]["optimal_loops"])
            joint, compute = abs(actual - math.log2(f["joint"])), abs(actual - math.log2(f["compute"]))
            wins += joint < compute
            lines.append(f"- {r['question']['digits']} digits, width {r['question']['width']}, "
                         f"{r['question']['target'] / 10:g} PF: measured {2 ** actual:.2f}; joint {f['joint']:.2f} "
                         f"(error {joint:.2f}), compute-only {f['compute']:.2f} (error {compute:.2f}).")
        mean_joint = statistics.mean(abs(math.log2(r["outcome"]["optimal_loops"])
                                         - math.log2(r["question"]["forecast"]["joint"])) for r in held)
        mean_compute = statistics.mean(abs(math.log2(r["outcome"]["optimal_loops"])
                                           - math.log2(r["question"]["forecast"]["compute"])) for r in held)
        status = "pending"
        if _finished(recent, HOLDOUT):
            status = ("unscored" if len(held) < 3 else "supported"
                      if wins >= math.ceil(2 * len(held) / 3) and mean_joint < mean_compute else "not supported")
        lines.append(f"H22.4 held-out prediction: **{status}**. Joint law closer on {wins}/{len(held)} "
                     f"scored slices; mean absolute log2 error {mean_joint:.2f} vs. {mean_compute:.2f}.")
    elif not fits:
        lines.append("H22.4 joint law: pending (needs six scored core slices across lengths and widths).")
    return lines


def measurements(plan: dict, tests: list[dict], rates: dict) -> list[str]:
    lines = ["| Loops | Rate | Updates | Hard loss (geo. mean) | Hard accuracy | Learned | Mean wall s |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, settings in plan["arms"].items():
        rows = [t for t in tests if t["arm"] == name]
        geo = math.exp(statistics.mean(math.log(max(t["test_loss"], 1e-12)) for t in rows))
        lines.append(f"| {settings['config']['loops']} | {rates[name]:g} | {settings['steps']:,} | {geo:.5f} | "
                     f"{statistics.mean(t['test_hard'] for t in rows):.2f}% | "
                     f"{sum(t['validation_c0'] >= 90 for t in rows)}/{len(rows)} | "
                     f"{statistics.mean(t['wall_seconds'] for t in rows):.1f} |")
    return lines
