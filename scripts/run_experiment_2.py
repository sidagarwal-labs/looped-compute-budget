"""Run Experiment 2 end to end, exactly as fixed in docs/protocol-2.md.

Waits until Experiment 1 has finished, so the two never share the GPU. Restartable:
finished runs and evaluations are reused. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_2.py
"""

import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.analysis import evaluate_hypotheses, final_scores, report  # noqa: E402
from loopbudget.explore import depth_table, ripple_breakdown  # noqa: E402
from loopbudget.report import collect, plot, table, write_csv  # noqa: E402
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device,  # noqa: E402
                              sweep)
from run_experiment_1 import keep_awake  # noqa: E402

ARMS = [(2, 1), (2, 3), (2, 6), (6, 1)]
BUDGET = 48_000
TRAIN_MAX_CASCADE = 1
SEEDS = [1, 2, 3, 4, 5]
TEST_PER_BUCKET = 400
TEST_LOOPS = [1, 2, 3, 4, 6, 8, 12]
EXP1_RUNS, RUNS = ROOT / "runs" / "exp1", ROOT / "runs" / "exp2"
EXP1_RESULTS, RESULTS = ROOT / "results" / "experiment-1", ROOT / "results" / "experiment-2"
EXP1_LOG, LOG = ROOT / "runs" / "exp1-pipeline.log", ROOT / "runs" / "exp2-pipeline.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def wait_for_experiment_1() -> None:
    logged = False
    while not (EXP1_LOG.exists() and "Done:" in EXP1_LOG.read_text(encoding="utf-8")):
        if not logged:
            log("Waiting for Experiment 1 to finish")
            logged = True
        time.sleep(60)


def holdout_cost(split: str) -> str:
    """Experiment 1 minus Experiment 2 accuracy at the same budget, paired by seed."""
    seen, _ = final_scores(EXP1_RUNS, split)
    unseen, _ = final_scores(RUNS, split)
    lines = ["Experiment 1 minus Experiment 2 accuracy (points), mean over seeds "
             "(seeds where Experiment 1 is higher):", "",
             "| Arm | " + " | ".join(f"cascade {k}" for k in range(5)) + " |",
             "| --- |" + " ---: |" * 5]
    for key in sorted(unseen):
        if key not in seen:
            continue
        seeds = sorted(set(seen[key]) & set(unseen[key]))
        cells = []
        for k in range(5):
            diffs = [seen[key][s][k] - unseen[key][s][k] for s in seeds]
            cells.append(f"{statistics.mean(diffs):+.1f} ({sum(d > 0 for d in diffs)}/{len(diffs)})")
        lines.append(f"| {key[1]}x{key[2]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def evaluate_depth(runs: Path, device) -> None:
    for run in find_runs(runs):
        if not (run / "eval-test-depth.json").exists():
            evaluate_run(run, "test", device, TEST_PER_BUCKET, TEST_LOOPS)


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    keep_awake()
    wait_for_experiment_1()
    device = resolve_device("cuda")
    choices = json.loads((EXP1_RESULTS / "learning-rates.json").read_text(encoding="utf-8"))
    base = TrainConfig(budget=BUDGET, train_max_cascade=TRAIN_MAX_CASCADE)

    log("Stage 1: training without cascades >= 2 (seeds 1-5)")
    for seed in SEEDS:
        for blocks, loops in ARMS:
            sweep(base, RUNS, [blocks], [loops], [BUDGET], [choices[f"{blocks}x{loops}"]],
                  [seed], device, log)
        log(f"Seed {seed} complete")

    log("Stage 2: test split, scored once")
    for run in find_runs(RUNS):
        if not (run / "eval-test.json").exists():
            evaluate_run(run, "test", device, TEST_PER_BUCKET)
    rows = collect(RUNS, "test")
    write_csv(rows, RESULTS / "test.csv")
    plot(rows, RESULTS / "test.png")
    (RESULTS / "test.md").write_text(table(rows) + "\n", encoding="utf-8")
    scores, failed = final_scores(RUNS, "test")
    (RESULTS / "analysis.md").write_text(report(evaluate_hypotheses(scores), failed),
                                         encoding="utf-8")
    log("Primary analysis written: results/experiment-2/analysis.md")

    log("Stage 3: exploratory (test-time loops, ripple, holdout cost)")
    evaluate_depth(RUNS, device)
    (RESULTS / "exploratory.md").write_text(
        holdout_cost("test") + "\n" + ripple_breakdown(RUNS, "test") + "\n"
        + depth_table(RUNS, "test"), encoding="utf-8")
    evaluate_depth(EXP1_RUNS, device)
    (EXP1_RESULTS / "exploratory.md").write_text(
        ripple_breakdown(EXP1_RUNS, "test") + "\n" + depth_table(EXP1_RUNS, "test"),
        encoding="utf-8")
    log("Done: results/experiment-2/analysis.md")


if __name__ == "__main__":
    main()
