"""Exploratory rate check for 2x1 and 2x3 (docs/rate-check.md).

Experiment 1 tuned each arm's rate on one seed at 24,000 block-steps. This fills its grid
(3e-4, 1e-3, 3e-3) for 2x1 and 2x3 at 48,000 and 96,000 block-steps where runs exist,
picks each arm's rate by mean final validation macro accuracy over seeds 1-5 (ties go to
the lower rate), and compares the arms on test cascades 2-3. Runs that are not yet
test-scored are left out of the test columns. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\rate_check.py
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from loopbudget.analysis import compare_arms  # noqa: E402
from run_experiment_6 import gap_lines  # noqa: E402

SOURCES = [ROOT / "runs" / name for name in ("exp1", "exp6", "exp1-rate-check")]
BUDGETS = [48_000, 96_000]
LOOPS = [1, 3]
RATES = [3e-4, 1e-3, 3e-3]
EXP1_RATES = {1: 3e-3, 3: 1e-3}
SEEDS = [1, 2, 3, 4, 5]
PRIMARY = (2, 3)
OUTPUT = ROOT / "results" / "rate-check" / "analysis.md"

Scores = dict[tuple[int, int, float], dict[int, dict[int, float]]]


def load(split: str, sources: list[Path] = SOURCES, seeds: list[int] = SEEDS,
         loops: list[int] = LOOPS) -> Scores:
    """{(budget, loops, lr): {seed: {cascade: accuracy %}}} for plain 2-block runs."""
    scores: Scores = defaultdict(dict)
    for source in sources:
        if not source.exists():
            continue
        for run in sorted(path for path in source.iterdir() if path.is_dir()):
            if (run / "metrics.json").exists():
                metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                config = metrics["config"]
                if split == "validation":
                    buckets = metrics["validation"]["buckets"]
                elif (run / f"eval-{split}.json").exists():
                    report = json.loads((run / f"eval-{split}.json").read_text(encoding="utf-8"))
                    buckets = report["results"][str(config["loops"])]["buckets"]
                else:
                    continue
                accuracy = {int(k): 100 * v["accuracy"] for k, v in buckets.items()}
            elif (run / "failed.json").exists():
                config = json.loads((run / "failed.json").read_text(encoding="utf-8"))["config"]
                accuracy = {k: 0.0 for k in range(config["digits"] + 1)}
            else:
                continue
            if (config["blocks"] != 2 or config["loops"] not in loops
                    or config["init_seed"] not in seeds
                    or config.get("answer_format", "plain") != "plain"
                    or config.get("train_max_cascade", 20) < config["digits"]):
                continue
            scores[(config["budget"], config["loops"], config["lr"])][config["init_seed"]] = accuracy
    return dict(scores)


def mean(by_seed: dict[int, dict[int, float]], cascades) -> float:
    return statistics.mean(statistics.mean(acc[k] for k in cascades) for acc in by_seed.values())


def complete(scores: Scores, key, seeds: list[int] = SEEDS) -> bool:
    return key in scores and set(scores[key]) == set(seeds)


def select(validation: Scores, budget: int, loops: int) -> tuple[float | None, bool]:
    """Rate with the highest mean validation macro accuracy, and whether the grid is full."""
    tried = [lr for lr in RATES if complete(validation, (budget, loops, lr))]
    if not tried:
        return None, False
    best = max(tried, key=lambda lr: (mean(validation[(budget, loops, lr)], range(5)), -lr))
    return best, len(tried) == len(RATES)


def write() -> str:
    validation, test = load("validation"), load("test")
    lines = ["# Rate check: 2x1 and 2x3 at each arm's best rate", "",
             "Exploratory. Experiment 1's rate grid (3e-4, 1e-3, 3e-3) for 2x1 and 2x3; each arm "
             "takes the rate with the highest mean final validation macro accuracy over seeds 1-5 "
             "(ties to the lower rate). Gaps are 2x3 minus 2x1 on test cascades 2-3, paired by "
             "seed; rule: mean >= 5 points and > 0 in at least 4 of 5 seeds (docs/rate-check.md).",
             "", "## Accuracy by rate (%), selected rate in bold", "",
             "| Budget | Arm | Rate | Validation macro | Validation 2-3 | Test 0 | Test 2-3 | Test 2-4 |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    selected = {}
    for budget in BUDGETS:
        for loops in LOOPS:
            selected[(budget, loops)] = select(validation, budget, loops)
            for lr in RATES:
                key = (budget, loops, lr)
                if not complete(validation, key):
                    continue
                cells = [f"{mean(validation[key], range(5)):.1f}", f"{mean(validation[key], PRIMARY):.1f}"]
                cells += ([f"{mean(test[key], ks):.1f}" for ks in ((0,), PRIMARY, (2, 3, 4))]
                          if complete(test, key) else ["-"] * 3)
                rate = f"**{lr:g}**" if lr == selected[(budget, loops)][0] else f"{lr:g}"
                lines.append(f"| {budget:,} | 2x{loops} | {rate} | " + " | ".join(cells) + " |")
    lines += ["", "## 2x3 minus 2x1, test cascades 2-3", ""]
    for budget in BUDGETS:
        pairs = [("Experiment 1 rates", EXP1_RATES)]
        rates = {loops: selected[(budget, loops)][0] for loops in LOOPS}
        if all(rates.values()):
            full = all(selected[(budget, loops)][1] for loops in LOOPS)
            pairs.append(("selected rates" + ("" if full else " (partial grid)"), rates))
        for label, rate in pairs:
            keys = {loops: (budget, loops, rate[loops]) for loops in LOOPS}
            if all(complete(test, key) for key in keys.values()):
                result = compare_arms(test[keys[3]], test[keys[1]], cascades=PRIMARY)
                lines += gap_lines(f"{budget:,}, {label} (2x1 {rate[1]:g}, 2x3 {rate[3]:g})", result)
    text = "\n".join(lines) + "\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    print(write())
