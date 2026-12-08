"""Run Experiment 1 end to end, exactly as fixed in docs/protocol.md.

Restartable: finished runs and evaluations are reused. Keeps Windows from sleeping
while it runs. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_1.py
"""

import ctypes
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.analysis import evaluate_hypotheses, final_scores, report, select_learning_rates  # noqa: E402
from loopbudget.report import collect, plot, table, write_csv  # noqa: E402
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device,  # noqa: E402
                              sweep, write_json)

ARMS = [(2, 1), (2, 2), (2, 3), (2, 4), (2, 6), (6, 1)]
LRS = [3e-4, 1e-3, 3e-3]
LR_BUDGET = 24_000
BUDGETS = [12_000, 24_000, 48_000]
SEEDS = [1, 2, 3, 4, 5]
TEST_PER_BUCKET = 400
LR_RUNS, RUNS = ROOT / "runs" / "exp1-lr", ROOT / "runs" / "exp1"
RESULTS = ROOT / "results" / "experiment-1"
LOG = ROOT / "runs" / "exp1-pipeline.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def keep_awake() -> None:
    if sys.platform == "win32":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    keep_awake()
    device = resolve_device("cuda")
    base = TrainConfig()

    log("Stage 1: learning rates (seed 0, validation)")
    for blocks, loops in ARMS:
        sweep(base, LR_RUNS, [blocks], [loops], [LR_BUDGET], LRS, [0], device, log)
    scores, failed = final_scores(LR_RUNS, "validation")
    choices = select_learning_rates(scores)
    write_json(RESULTS / "learning-rates.json",
               {f"{b}x{l}": lr for (b, l), lr in choices.items()})
    rows = collect(LR_RUNS, "validation")
    write_csv(rows, RESULTS / "lr-validation.csv")
    (RESULTS / "lr-validation.md").write_text(
        table(rows) + ("\n\nDiverged: " + ", ".join(failed) if failed else "") + "\n",
        encoding="utf-8")
    log("Chosen rates: " + ", ".join(f"{b}x{l}={lr:g}" for (b, l), lr in choices.items()))

    log("Stage 2: confirmatory runs (seeds 1-5)")
    for seed in SEEDS:
        for blocks, loops in ARMS:
            sweep(base, RUNS, [blocks], [loops], BUDGETS, [choices[(blocks, loops)]], [seed],
                  device, log)
        log(f"Seed {seed} complete")

    log("Stage 3: test split, scored once")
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
    log("Done: results/experiment-1/analysis.md")


if __name__ == "__main__":
    main()
