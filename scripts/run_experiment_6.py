"""Run Experiment 6 end to end, exactly as fixed in docs/protocol-6.md.

Waits for Experiment 5, then trains Experiment 1's arms at 96,000 block-steps and sets them
beside Experiment 1's three budgets. Restartable: finished runs and evaluations are reused.
Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_6.py           # train, write
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_6.py --write   # rewrite results only
"""

import json
import math
from pathlib import Path
import statistics
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.analysis import (HARD, T_975, arm_scores, best_loops, compare_arms,  # noqa: E402
                                 evaluate_hypotheses, final_scores, onset_steps, report)
from loopbudget.report import collect, plot as plot_cascades, table, write_csv  # noqa: E402
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device,  # noqa: E402
                              sweep)
from run_experiment_1 import ARMS, BUDGETS as EXP1_BUDGETS, SEEDS, TEST_PER_BUCKET  # noqa: E402
from run_experiment_1 import keep_awake  # noqa: E402
from run_experiment_4 import median_onset, steps_text  # noqa: E402

BUDGET = 96_000
BUDGETS = EXP1_BUDGETS + [BUDGET]
PRIMARY = (2, 3)
LEARNED = 90.0
RUNS, EXP1_RUNS, EXP4_RUNS = ROOT / "runs" / "exp6", ROOT / "runs" / "exp1", ROOT / "runs" / "exp4"
RATES = ROOT / "results" / "experiment-1" / "learning-rates.json"
RESULTS = ROOT / "results" / "experiment-6"
LOG, EXP5_LOG = ROOT / "runs" / "exp6-pipeline.log", ROOT / "runs" / "exp5-pipeline.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def wait_for_experiment_5() -> None:
    logged = False
    while not (EXP5_LOG.exists() and "Done:" in EXP5_LOG.read_text(encoding="utf-8")):
        if not logged:
            log("Waiting for Experiment 5 to finish")
            logged = True
        time.sleep(60)


def experiment_1_rates() -> dict[tuple[int, int], float]:
    rates = json.loads(RATES.read_text(encoding="utf-8"))
    return {tuple(int(n) for n in arm.split("x")): lr for arm, lr in rates.items()}


def name(arm: tuple[int, int]) -> str:
    return f"{arm[0]}x{arm[1]}"


def mean_over(by_seed: dict[int, dict[int, float]], cascades: tuple[int, ...]) -> list[float]:
    return [statistics.mean(acc[k] for k in cascades) for _, acc in sorted(by_seed.items())]


def interval(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    half = T_975[min(len(values) - 1, max(T_975))] * statistics.stdev(values) / math.sqrt(len(values))
    return mean - half, mean + half


def gap_lines(label: str, result: dict) -> list[str]:
    low, high = interval(result["gaps"])
    return [f"- {label}: {result['mean']:+.1f} points, 95% interval [{low:+.1f}, {high:+.1f}], "
            f"{result['agreeing']}/{len(result['seeds'])} seeds > 0. Verdict: **{result['verdict']}**.",
            "  - Per seed: " + ", ".join(f"seed {s}: {g:+.1f}"
                                         for s, g in zip(result["seeds"], result["gaps"]))]


def frontier_rows(scores: dict, cascades: tuple[int, ...]) -> list[str]:
    loops = [l for b, l in ARMS if b == 2]
    lines = ["| Budget | " + " | ".join(name(arm) for arm in ARMS) + " | Best 2-block loops |",
             "| ---: |" + " ---: |" * len(ARMS) + " ---: |"]
    for budget in BUDGETS:
        try:
            by_arm = {arm: arm_scores(scores, budget, *arm) for arm in ARMS}
        except ValueError:
            continue
        best = best_loops({l: by_arm[(2, l)] for l in loops}, cascades)
        lines.append(f"| {budget:,} | " + " | ".join(
            f"{statistics.mean(mean_over(by_arm[arm], cascades)):.1f}" for arm in ARMS)
                     + f" | {best} |")
    return lines


def learning_rows(rates: dict) -> list[str]:
    validation, _ = final_scores(RUNS, "validation")
    onsets = onset_steps(EXP4_RUNS)
    lines = ["| Arm | LR | Steps | Experiment 4 median onset | Predicted | Seeds with final "
             "validation cascade-0 >= 90% |", "| --- | ---: | ---: | ---: | --- | ---: |"]
    for arm in ARMS:
        steps = BUDGET // (arm[0] * arm[1])
        onset = median_onset(onsets[(*arm, rates[arm])])
        learned = [acc[0] >= LEARNED for acc in arm_scores(validation, BUDGET, *arm).values()]
        lines.append(f"| {name(arm)} | {rates[arm]:g} | {steps:,} | {steps_text(onset)} | "
                     f"{'learns' if steps >= onset else 'not yet'} | "
                     f"{sum(learned)}/{len(learned)} |")
    return lines


def plot_frontier(scores: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for axis, cascades, title in ((axes[0], (0,), "Cascade 0"),
                                  (axes[1], PRIMARY, "Cascades 2-3 (primary)")):
        for index, arm in enumerate(ARMS):
            points = []
            for budget in BUDGETS:
                try:
                    values = mean_over(arm_scores(scores, budget, *arm), cascades)
                except ValueError:
                    continue
                spread = statistics.stdev(values) if len(values) > 1 else 0.0
                points.append((budget, statistics.mean(values), spread))
            if points:
                x, y, e = zip(*points)
                axis.errorbar([v * (1 + 0.015 * (index - 2.5)) for v in x], y, yerr=e,
                              marker="o", capsize=3, ls="--" if arm[0] != 2 else "-",
                              label=f"{arm[0]} blocks x {arm[1]} loop{'s' if arm[1] != 1 else ''}")
        axis.set(xscale="log", xlabel="Training compute (block-steps)", title=title)
        axis.set_xticks(BUDGETS)
        axis.set_xticklabels([f"{b // 1000}k" for b in BUDGETS])
        axis.minorticks_off()
        axis.grid(True, alpha=0.3)
    axes[0].set(ylabel="Test accuracy (%), mean ± sd", ylim=(-3, 103))
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_results() -> None:
    rates = experiment_1_rates()
    scores6, failed = final_scores(RUNS, "test")
    scores1, _ = final_scores(EXP1_RUNS, "test")
    scores = {**scores1, **scores6}
    looped, reference = arm_scores(scores6, BUDGET, 2, 3), arm_scores(scores6, BUDGET, 2, 1)
    h8 = compare_arms(looped, reference, PRIMARY)
    loops = [l for b, l in ARMS if b == 2]
    best = best_loops({l: arm_scores(scores6, BUDGET, 2, l) for l in loops}, PRIMARY)
    lines = ["# Experiment 6: loops versus steps at 96,000 block-steps", "",
             f"Experiment 1's arms and learning rates at {BUDGET:,} block-steps, seeds 1-5, cosine "
             f"schedule, test split ({TEST_PER_BUCKET} problems per cascade). Budgets 12,000-48,000 "
             "are the Experiment 1 runs. Primary metric: mean test accuracy on cascades 2 and 3 "
             "(docs/protocol-6.md).", "",
             "## H8: 2x3 minus 2x1 at 96,000, cascades 2-3", ""]
    lines += gap_lines("H8", h8)
    lines += ["", "## H9: best 2-block loop count (mean accuracy on cascades 2-3, %)", ""]
    lines += frontier_rows(scores, PRIMARY)
    lines += ["", f"- H9: best loop count at {BUDGET:,} is {best}. Verdict: "
              f"**{'supported' if best >= 3 else 'not supported'}** (supported if >= 3)."]
    lines += ["", "## Secondary", "", "### 2x3 minus 2x1 on cascades 2-4 and at 48,000", ""]
    lines += gap_lines(f"Cascades 2-4 at {BUDGET:,}", compare_arms(looped, reference, HARD))
    lines += gap_lines("Cascades 2-3 at 48,000 (Experiment 1)",
                       compare_arms(arm_scores(scores1, 48_000, 2, 3),
                                    arm_scores(scores1, 48_000, 2, 1), PRIMARY))
    lines += ["", "### Mean accuracy on cascades 2-4 (%)", ""]
    lines += frontier_rows(scores, HARD)
    lines += ["", "### Learning, against Experiment 4's onset steps", ""]
    lines += learning_rows(rates)
    lines += ["", f"### Experiment 1's rules at {BUDGET:,}", ""]
    lines += [report(evaluate_hypotheses(scores6), failed).strip()]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_frontier(scores, RESULTS / "frontier.png")
    rows = collect(RUNS, "test")
    write_csv(rows, RESULTS / "test.csv")
    plot_cascades(rows, RESULTS / "test.png")
    (RESULTS / "test.md").write_text(table(rows) + "\n", encoding="utf-8")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if "--write" in sys.argv:
        write_results()
        return
    keep_awake()
    wait_for_experiment_5()
    device = resolve_device("cuda")
    rates = experiment_1_rates()
    log(f"Training: {BUDGET:,} block-steps, seeds 1-5, Experiment 1 rates "
        + ", ".join(f"{name(arm)}={rates[arm]:g}" for arm in ARMS))
    for seed in SEEDS:
        for arm in ARMS:
            sweep(TrainConfig(), RUNS, [arm[0]], [arm[1]], [BUDGET], [rates[arm]], [seed],
                  device, log)
        log(f"Seed {seed} complete")
    log("Test split, scored once")
    for run in find_runs(RUNS):
        if not (run / "eval-test.json").exists():
            evaluate_run(run, "test", device, TEST_PER_BUCKET)
    write_results()
    log("Done: results/experiment-6/analysis.md")


if __name__ == "__main__":
    main()
