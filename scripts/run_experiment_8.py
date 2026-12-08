"""Run Experiment 8 end to end, exactly as fixed in docs/protocol-8.md.

Reuses the 96,000-block-step validation grid on seeds 1-5, extends an arm's rate grid once if
needed, then tests the selected rates on fresh seeds 11-15. Test scoring uses evaluation seed
20261209. Restartable: finished runs and evaluations are reused.
"""

from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from loopbudget.analysis import compare_arms  # noqa: E402
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device,  # noqa: E402
                              sweep)
from rate_check import complete, load, mean  # noqa: E402
from run_experiment_1 import TEST_PER_BUCKET, keep_awake  # noqa: E402
from run_experiment_6 import gap_lines  # noqa: E402

BUDGET = 96_000
LOOPS = [1, 3]
GRID = [3e-4, 1e-3, 3e-3]
EDGE = {3e-4: 1.5e-4, 3e-3: 6e-3}
SELECTION_SEEDS = [1, 2, 3, 4, 5]
CONFIRMATION_SEEDS = [11, 12, 13, 14, 15]
TEST_EVAL_SEED = 20261209
PRIMARY = (2, 3)
MACRO = range(5)
LEARNED = 90.0
SELECT_RUNS = ROOT / "runs" / "exp8-select"
RUNS = ROOT / "runs" / "exp8"
SOURCES = [ROOT / "runs" / "exp6", ROOT / "runs" / "exp1-rate-check", SELECT_RUNS]
RESULTS = ROOT / "results" / "experiment-8"
LOG = ROOT / "runs" / "exp8-pipeline.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def selection_scores():
    return load("validation", SOURCES, SELECTION_SEEDS, LOOPS)


def pick(validation, loops: int, rates: list[float]) -> float | None:
    """Best complete rate by mean validation macro; ties go to the lower rate."""
    tried = [rate for rate in rates
             if complete(validation, (BUDGET, loops, rate), SELECTION_SEEDS)]
    if not tried:
        return None
    return max(tried, key=lambda rate: (mean(
        validation[(BUDGET, loops, rate)], MACRO), -rate))


def select_rates(validation) -> dict[int, float]:
    chosen = {}
    for loops in LOOPS:
        first = pick(validation, loops, GRID)
        if first is None:
            raise RuntimeError(f"No complete selection grid for 2x{loops} at {BUDGET:,}")
        if first in EDGE and not complete(
                validation, (BUDGET, loops, EDGE[first]), SELECTION_SEEDS):
            raise RuntimeError(f"Missing grid-edge rate {EDGE[first]:g} for 2x{loops}")
        candidates = GRID + ([EDGE[first]] if first in EDGE else [])
        chosen[loops] = pick(validation, loops, candidates)
        if chosen[loops] is None:
            raise RuntimeError(f"No complete selected rate for 2x{loops} at {BUDGET:,}")
    return chosen


def train_selection(device) -> dict[int, float]:
    for loops in LOOPS:
        validation = selection_scores()
        missing = [rate for rate in GRID
                   if not complete(validation, (BUDGET, loops, rate), SELECTION_SEEDS)]
        if missing:
            log(f"Stage 1: fill 2x{loops} selection rates " +
                ", ".join(f"{rate:g}" for rate in missing))
            sweep(TrainConfig(), SELECT_RUNS, [2], [loops], [BUDGET], missing,
                  SELECTION_SEEDS, device, log, workers=2)

        validation = selection_scores()
        first = pick(validation, loops, GRID)
        if first is None:
            raise RuntimeError(f"No complete selection grid for 2x{loops} at {BUDGET:,}")
        if first in EDGE:
            edge = EDGE[first]
            validation = selection_scores()
            if not complete(validation, (BUDGET, loops, edge), SELECTION_SEEDS):
                log(f"Grid edge: 2x{loops} at {BUDGET:,} selected {first:g}; adding {edge:g}")
                sweep(TrainConfig(), SELECT_RUNS, [2], [loops], [BUDGET], [edge],
                      SELECTION_SEEDS, device, log, workers=2)

    chosen = select_rates(selection_scores())
    log("Selected rates: " + ", ".join(f"2x{loops}={rate:g}"
                                      for loops, rate in chosen.items()))
    return chosen


def selection_rows(validation, chosen: dict[int, float]) -> list[str]:
    lines = ["| Arm | Rate | Validation macro | Validation 2-3 | Seeds |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for loops in LOOPS:
        first = pick(validation, loops, GRID)
        candidates = GRID + ([EDGE[first]] if first in EDGE else [])
        for rate in candidates:
            key = (BUDGET, loops, rate)
            if key not in validation:
                continue
            scores = validation[key]
            label = f"**{rate:g}**" if rate == chosen[loops] else f"{rate:g}"
            if complete(validation, key, SELECTION_SEEDS):
                macro = f"{mean(scores, MACRO):.1f}"
                hard = f"{mean(scores, PRIMARY):.1f}"
            else:
                macro, hard = "-", "-"
            lines.append(f"| 2x{loops} | {label} | {macro} | {hard} | {len(scores)} |")
    return lines


def write_results(chosen: dict[int, float]) -> None:
    validation = selection_scores()
    test = load("test", [RUNS], CONFIRMATION_SEEDS, LOOPS)
    confirm_validation = load("validation", [RUNS], CONFIRMATION_SEEDS, LOOPS)
    keys = {loops: (BUDGET, loops, chosen[loops]) for loops in LOOPS}
    for loops, key in keys.items():
        if not complete(test, key, CONFIRMATION_SEEDS):
            raise RuntimeError(f"Missing test scores for 2x{loops} at {BUDGET:,}")
        if not complete(confirm_validation, key, CONFIRMATION_SEEDS):
            raise RuntimeError(f"Missing validation scores for 2x{loops} at {BUDGET:,}")
    result = compare_arms(test[keys[3]], test[keys[1]], cascades=PRIMARY)
    lines = [
        "# Experiment 8: fresh-seed confirmation at 96,000 block-steps",
        "",
        "Rates are selected on validation seeds 1-5; selected arms are trained on fresh seeds "
        f"11-15 and test-scored at evaluation seed {TEST_EVAL_SEED} ({TEST_PER_BUCKET} problems "
        "per cascade). The test seed changes examples inside the existing hash-based test "
        "split; 18/800 primary-bucket examples overlap the previously used test sample. "
        "(docs/protocol-8.md).",
        "",
        "## Rate selection (seeds 1-5, validation, %)",
        "",
    ]
    lines += selection_rows(validation, chosen)
    lines += ["", "## H12: 2x3 minus 2x1, test cascades 2-3 (seeds 11-15)", ""]
    lines += gap_lines(f"96,000 (2x1 {chosen[1]:g}, 2x3 {chosen[3]:g})", result)
    lines += ["", "## Test accuracy by cascade at selected rates (%)", "",
              "| Arm | Rate | " + " | ".join(f"Cascade {k}" for k in range(5))
              + " | Cascades 2-3 | Learned |",
              "| --- | ---: |" + " ---: |" * 7]
    for loops in LOOPS:
        key = keys[loops]
        per_cascade = [statistics.mean(test[key][seed][cascade]
                                       for seed in CONFIRMATION_SEEDS)
                       for cascade in range(5)]
        learned = sum(confirm_validation[key][seed][0] >= LEARNED
                      for seed in CONFIRMATION_SEEDS)
        lines.append(f"| 2x{loops} | {chosen[loops]:g} | "
                     + " | ".join(f"{value:.1f}" for value in per_cascade)
                     + f" | {statistics.mean((per_cascade[2], per_cascade[3])):.1f} "
                     + f"| {learned}/{len(CONFIRMATION_SEEDS)} |")
    lines += ["", "## Limitations", "",
              "- One task, one width and one compute budget.",
              "- The test seed is new, but the test split has been used before; cascades 2-3 "
              "share 18 of 800 examples with the previous sample.",
              "- The selected edge extension is tested once and remains a grid-edge limitation."]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if "--write" in sys.argv:
        write_results(select_rates(selection_scores()))
        return
    keep_awake()
    device = resolve_device("cuda")
    log("Stage 1: validation rate selection on seeds 1-5")
    chosen = train_selection(device)
    log("Stage 2: selected rates on fresh seeds 11-15")
    for seed in CONFIRMATION_SEEDS:
        for loops in LOOPS:
            sweep(TrainConfig(), RUNS, [2], [loops], [BUDGET], [chosen[loops]], [seed],
                  device, log, workers=2)
        log(f"Seed {seed} complete")
    log(f"Stage 3: test split, scored once at evaluation seed {TEST_EVAL_SEED}")
    for run in find_runs(RUNS):
        if not (run / "eval-test.json").exists():
            evaluate_run(run, "test", device, TEST_PER_BUCKET, eval_seed=TEST_EVAL_SEED)
    write_results(chosen)
    log("Done: results/experiment-8/analysis.md")


if __name__ == "__main__":
    main()
