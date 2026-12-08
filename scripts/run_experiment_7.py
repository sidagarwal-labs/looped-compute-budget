"""Run Experiment 7 end to end, exactly as fixed in docs/protocol-7.md.

Waits for the exploratory rate grid, fills a five-rate grid for 2x1 and 2x3 at 24,000 and
48,000 block-steps on seeds 1-5, selects each arm's rate per budget on validation, trains the
selected rates on fresh seeds 6-10 and scores those on the test split. Restartable: finished
runs and evaluations are reused. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_7.py           # train, write
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_7.py --write   # rewrite results only
"""

from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from loopbudget.analysis import HARD, compare_arms  # noqa: E402
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device,  # noqa: E402
                              sweep)
from rate_check import complete, load, mean  # noqa: E402
from run_experiment_1 import TEST_PER_BUCKET, keep_awake  # noqa: E402
from run_experiment_6 import gap_lines  # noqa: E402

BUDGETS = [24_000, 48_000]
LOOPS = [1, 3]
GRID = [3e-4, 5e-4, 1e-3, 2e-3, 3e-3]
EDGE = {3e-4: 1.5e-4, 3e-3: 6e-3}
EXP1_RATES = {1: 3e-3, 3: 1e-3}
SELECTION_SEEDS = [1, 2, 3, 4, 5]
SEEDS = [6, 7, 8, 9, 10]
PRIMARY = (2, 3)
MACRO = range(5)
LEARNED = 90.0
SELECT_RUNS, RUNS = ROOT / "runs" / "exp7-select", ROOT / "runs" / "exp7"
SOURCES = [ROOT / "runs" / "exp1", ROOT / "runs" / "exp1-rate-check", SELECT_RUNS]
RESULTS = ROOT / "results" / "experiment-7"
LOG, GRID_LOG = ROOT / "runs" / "exp7-pipeline.log", ROOT / "runs" / "rate-grid.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def wait_for_rate_grid() -> None:
    logged = False
    while not (GRID_LOG.exists() and "grid trained" in GRID_LOG.read_text(encoding="utf-8")):
        if not logged:
            log("Waiting for the exploratory rate grid to finish")
            logged = True
        time.sleep(60)


def selection_scores():
    return load("validation", SOURCES, SELECTION_SEEDS, LOOPS)


def pick(validation, budget: int, loops: int, rates: list[float],
         cascades=MACRO) -> float | None:
    """Highest mean final validation accuracy over seeds 1-5; ties go to the lower rate."""
    tried = [lr for lr in rates if complete(validation, (budget, loops, lr), SELECTION_SEEDS)]
    if not tried:
        return None
    return max(tried, key=lambda lr: (mean(validation[(budget, loops, lr)], cascades), -lr))


def select(validation, cascades=MACRO) -> dict[tuple[int, int], tuple[float | None, float | None]]:
    """{(budget, loops): (selected rate, first pick on the grid)} with the one-time edge step."""
    chosen = {}
    for budget in BUDGETS:
        for loops in LOOPS:
            first = pick(validation, budget, loops, GRID, cascades)
            rates = GRID + ([EDGE[first]] if first in EDGE else [])
            chosen[(budget, loops)] = (pick(validation, budget, loops, rates, cascades), first)
    return chosen


def train_selection(device) -> dict[tuple[int, int], float]:
    for budget in BUDGETS:
        for loops in LOOPS:
            validation = selection_scores()
            missing = [lr for lr in GRID
                       if not complete(validation, (budget, loops, lr), SELECTION_SEEDS)]
            if missing:
                sweep(TrainConfig(), SELECT_RUNS, [2], [loops], [budget], missing,
                      SELECTION_SEEDS, device, log)
    for (budget, loops), (_, first) in select(selection_scores()).items():
        if first in EDGE:
            log(f"Grid edge: 2x{loops} at {budget:,} picked {first:g}; adding {EDGE[first]:g}")
            sweep(TrainConfig(), SELECT_RUNS, [2], [loops], [budget], [EDGE[first]],
                  SELECTION_SEEDS, device, log)
    chosen = {cell: rate for cell, (rate, _) in select(selection_scores()).items()}
    log("Selected rates: " + ", ".join(f"2x{loops} at {budget:,} = {rate:g}"
                                      for (budget, loops), rate in chosen.items()))
    return chosen


def rate_label(rate: float | None) -> str:
    return "-" if rate is None else f"{rate:g}"


def selection_rows(validation, chosen) -> list[str]:
    lines = ["| Budget | Arm | Rate | Validation macro | Validation 2-3 | Seeds |",
             "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for budget in BUDGETS:
        for loops in LOOPS:
            for lr in sorted(GRID + list(EDGE.values())):
                key = (budget, loops, lr)
                if key not in validation:
                    continue
                by_seed = validation[key]
                rate = f"**{lr:g}**" if lr == chosen[(budget, loops)][0] else f"{lr:g}"
                cells = ([f"{mean(by_seed, MACRO):.1f}", f"{mean(by_seed, PRIMARY):.1f}"]
                         if complete(validation, key, SELECTION_SEEDS) else ["-", "-"])
                lines.append(f"| {budget:,} | 2x{loops} | {rate} | " + " | ".join(cells)
                             + f" | {len(by_seed)} |")
    return lines


def test_rows(test, validation, chosen) -> list[str]:
    lines = ["| Budget | Arm | Rate | Test 0 | Test 1 | Test 2 | Test 3 | Test 4 | Test 2-3 | "
             "Seeds with final validation cascade-0 >= 90% |",
             "| ---: | --- | ---: |" + " ---: |" * 7]
    for budget in BUDGETS:
        for loops in LOOPS:
            key = (budget, loops, chosen[(budget, loops)])
            if not complete(test, key, SEEDS):
                continue
            learned = sum(acc[0] >= LEARNED for acc in validation[key].values())
            lines.append(f"| {budget:,} | 2x{loops} | {key[2]:g} | "
                         + " | ".join(f"{mean(test[key], (k,)):.1f}" for k in range(5))
                         + f" | {mean(test[key], PRIMARY):.1f} | {learned}/{len(SEEDS)} |")
    return lines


def gap(test, budget: int, rates: dict[int, float], seeds: list[int], cascades) -> dict | None:
    keys = {loops: (budget, loops, rates[loops]) for loops in LOOPS}
    if not all(complete(test, key, seeds) for key in keys.values()):
        return None
    return compare_arms(test[keys[3]], test[keys[1]], cascades)


def write_results() -> None:
    validation = selection_scores()
    chosen = select(validation)
    rates = {budget: {loops: chosen[(budget, loops)][0] for loops in LOOPS} for budget in BUDGETS}
    test = load("test", [RUNS], SEEDS, LOOPS)
    confirm_validation = load("validation", [RUNS], SEEDS, LOOPS)
    exp1_test = load("test", [ROOT / "runs" / "exp1"], SELECTION_SEEDS, LOOPS)
    lines = ["# Experiment 7: 2x3 versus 2x1 with tuned rates on fresh seeds", "",
             "Each arm's rate is selected per budget on seeds 1-5 (final validation macro "
             "accuracy, five-rate grid); the selected rates are trained on seeds 6-10 and "
             f"scored on the test split ({TEST_PER_BUCKET} problems per cascade). Gaps are 2x3 "
             "minus 2x1, paired by seed (docs/protocol-7.md).", "",
             "## Rate selection (seeds 1-5, validation, %), selected rate in bold", ""]
    lines += selection_rows(validation, chosen)
    edges = [f"2x{loops} at {budget:,}" for (budget, loops), (_, first) in chosen.items()
             if first in EDGE]
    lines += ["", "Grid edge extension: " + (", ".join(edges) if edges else "none") + "."]
    lines += ["", "## Decision rules (seeds 6-10, test cascades 2-3)", ""]
    for label, budget in (("H10", 48_000), ("H11", 24_000)):
        result = gap(test, budget, rates[budget], SEEDS, PRIMARY)
        if result is not None:
            lines += gap_lines(f"{label}, {budget:,} (2x1 {rate_label(rates[budget][1])}, "
                               f"2x3 {rate_label(rates[budget][3])})", result)
    lines += ["", "## Test accuracy at the selected rates (seeds 6-10, %)", ""]
    lines += test_rows(test, confirm_validation, {cell: rate for cell, (rate, _) in chosen.items()})
    lines += ["", "## Secondary", "", "### Cascades 2-4 (seeds 6-10)", ""]
    for budget in BUDGETS:
        result = gap(test, budget, rates[budget], SEEDS, HARD)
        if result is not None:
            lines += gap_lines(f"{budget:,}", result)
    lines += ["", "### Experiment 1's rates and seeds (1-5), cascades 2-3, for reference", ""]
    for budget in BUDGETS:
        result = gap(exp1_test, budget, EXP1_RATES, SELECTION_SEEDS, PRIMARY)
        if result is not None:
            lines += gap_lines(f"{budget:,} (2x1 3e-3, 2x3 1e-3)", result)
    alternative = select(validation, PRIMARY)
    lines += ["", "### Selecting on validation cascades 2-3 instead of macro", ""]
    for (budget, loops), (rate, _) in chosen.items():
        other = alternative[(budget, loops)][0]
        lines.append(f"- 2x{loops} at {budget:,}: macro picks {rate_label(rate)}, cascades 2-3 "
                     f"pick {rate_label(other)}" + (" (same)" if other == rate else " (differs)"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if "--write" in sys.argv:
        write_results()
        return
    keep_awake()
    wait_for_rate_grid()
    device = resolve_device("cuda")
    log("Stage 1: rate grid " + ", ".join(f"{lr:g}" for lr in GRID)
        + " for 2x1 and 2x3 at 24,000 and 48,000, seeds 1-5")
    chosen = train_selection(device)
    log("Stage 2: selected rates on seeds 6-10")
    for seed in SEEDS:
        for budget in BUDGETS:
            for loops in LOOPS:
                sweep(TrainConfig(), RUNS, [2], [loops], [budget], [chosen[(budget, loops)]],
                      [seed], device, log)
        log(f"Seed {seed} complete")
    log("Test split, scored once")
    for run in find_runs(RUNS):
        if not (run / "eval-test.json").exists():
            evaluate_run(run, "test", device, TEST_PER_BUCKET)
    write_results()
    log("Done: results/experiment-7/analysis.md")


if __name__ == "__main__":
    main()
