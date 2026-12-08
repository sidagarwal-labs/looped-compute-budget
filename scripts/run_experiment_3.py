"""Run Experiment 3 end to end, exactly as fixed in docs/protocol-3.md.

Waits until Experiment 2 has finished, so experiments never share the GPU. Restartable:
finished runs and evaluations are reused. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_3.py
"""

import json
from pathlib import Path
import statistics
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.analysis import (HARD, arm_scores, compare_arms, final_scores,  # noqa: E402
                                 select_learning_rates)
from loopbudget.explore import faithfulness_table, ripple_breakdown  # noqa: E402
from loopbudget.report import collect, table, write_csv  # noqa: E402
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device,  # noqa: E402
                              sweep)
from run_experiment_1 import keep_awake  # noqa: E402

FORMATS = ("carries", "reversed")
BLOCKS, LOOPS = 2, 1
LR_BUDGET, LRS = 24_000, [3e-4, 1e-3, 3e-3]
PRIMARY_BUDGET, OTHER_BUDGETS = 48_000, [24_000, 12_000]
HOLDOUT = 1
SEEDS = [1, 2, 3, 4, 5]
TEST_PER_BUCKET = 400
RUNS, RESULTS = ROOT / "runs" / "exp3", ROOT / "results" / "experiment-3"
EXP1_RUNS, EXP2_RUNS = ROOT / "runs" / "exp1", ROOT / "runs" / "exp2"
EXP2_LOG, LOG = ROOT / "runs" / "exp2-pipeline.log", ROOT / "runs" / "exp3-pipeline.log"
REGIMES = ("seen", "unseen")
# (label, hypothesis, candidate, baseline); arms are "format blocksxloops"
COMPARISONS = [("primary", "carries 2x1", "plain 2x3"),
               ("secondary", "carries 2x1", "plain 2x1"),
               ("secondary", "reversed 2x1", "plain 2x3"),
               ("secondary", "reversed 2x1", "plain 2x1"),
               ("secondary", "carries 2x1", "reversed 2x1")]
ARM_ORDER = ["plain 2x1", "plain 2x3", "reversed 2x1", "carries 2x1"]


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def wait_for_experiment_2() -> None:
    logged = False
    while not (EXP2_LOG.exists() and "Done:" in EXP2_LOG.read_text(encoding="utf-8")):
        if not logged:
            log("Waiting for Experiment 2 to finish")
            logged = True
        time.sleep(60)


def directory(answer_format: str, regime: str) -> Path:
    if answer_format == "plain":
        return EXP1_RUNS if regime == "seen" else EXP2_RUNS
    return RUNS / (answer_format if regime == "seen" else f"{answer_format}-c{HOLDOUT}")


def base(answer_format: str, regime: str) -> TrainConfig:
    holdout = TrainConfig().train_max_cascade if regime == "seen" else HOLDOUT
    return TrainConfig(answer_format=answer_format, train_max_cascade=holdout)


def test_scores(split: str = "test") -> dict[tuple[str, str, int], dict[int, dict[int, float]]]:
    """{(regime, arm, budget): {seed: {cascade: accuracy}}} for every finished arm."""
    found = {}
    for regime in REGIMES:
        for arm in ARM_ORDER:
            answer_format, shape = arm.split()
            blocks, loops = map(int, shape.split("x"))
            path = directory(answer_format, regime)
            if not path.exists():
                continue
            scores, _ = final_scores(path, split)
            for budget in sorted({key[0] for key in scores}):
                if any(key[:3] == (budget, blocks, loops) for key in scores):
                    found[(regime, arm, budget)] = arm_scores(scores, budget, blocks, loops)
    return found


def analysis(found: dict) -> str:
    hard = lambda acc: statistics.mean(acc[k] for k in HARD)
    lines = ["# Experiment 3: test results", "",
             "Strict scoring: the whole output must be right, written carries included. "
             "Gap = candidate minus baseline, mean accuracy over cascades 2-4, paired by seed. "
             "Rule: supported if the mean gap is >= 5 points and positive in at least 4 of 5 "
             "seeds (docs/protocol-3.md).", "",
             "| Rule | Regime | Budget | Candidate - baseline | Gap, cascades 2-4 | Seeds > 0 "
             "| Gap, cascade 0 | Verdict |",
             "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |"]
    budgets = sorted({budget for _, _, budget in found}, reverse=True)
    per_seed = []
    for budget in budgets:
        for regime in REGIMES:
            for kind, candidate, baseline in COMPARISONS:
                keys = (regime, candidate, budget), (regime, baseline, budget)
                if not all(key in found for key in keys):
                    continue
                result = compare_arms(found[keys[0]], found[keys[1]])
                rule = kind
                if kind == "primary" and budget == PRIMARY_BUDGET:
                    rule = "H4" if regime == "seen" else "H5"
                    per_seed.append(f"- {rule} per seed: " + ", ".join(
                        f"seed {s}: {g:+.1f}" for s, g in zip(result["seeds"], result["gaps"])))
                elif kind == "primary":
                    rule = "secondary"
                lines.append(f"| {rule} | {regime} | {budget:,} | {candidate} - {baseline} | "
                             f"{result['mean']:+.1f} | {result['agreeing']}/{len(result['seeds'])} | "
                             f"{result['easy_gap']:+.1f} | {result['verdict']} |")
    lines += [""] + per_seed
    for budget in budgets:
        for regime in REGIMES:
            arms = [arm for arm in ARM_ORDER if (regime, arm, budget) in found]
            if not arms:
                continue
            cascades = sorted(next(iter(found[(regime, arms[0], budget)].values())))
            lines += ["", f"## {regime.capitalize()} cascades, {budget:,} block-steps", "",
                      "Mean accuracy (%) over seeds:", "",
                      "| Arm | Seeds | " + " | ".join(f"cascade {k}" for k in cascades)
                      + " | cascades 2-4 |",
                      "| --- | ---: |" + " ---: |" * (len(cascades) + 1)]
            for arm in arms:
                by_seed = found[(regime, arm, budget)]
                cells = [statistics.mean(acc[k] for acc in by_seed.values()) for k in cascades]
                lines.append(f"| {arm} | {len(by_seed)} | " + " | ".join(f"{v:.1f}" for v in cells)
                             + f" | {statistics.mean(hard(a) for a in by_seed.values()):.1f} |")
    return "\n".join(lines) + "\n"


def plot(found: dict, path: Path) -> None:
    hard = lambda acc: statistics.mean(acc[k] for k in HARD)
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for arm in ARM_ORDER:
        budgets = sorted(b for regime, name, b in found if regime == "seen" and name == arm)
        if budgets:
            values = [[hard(acc) for acc in found[("seen", arm, b)].values()] for b in budgets]
            means = [statistics.mean(v) for v in values]
            left.errorbar(budgets, means, marker="o", capsize=3, label=arm,
                          yerr=[[m - min(v) for m, v in zip(means, values)],
                                [max(v) - m for m, v in zip(means, values)]])
        key = ("unseen", arm, PRIMARY_BUDGET)
        if key in found:
            cascades = sorted(next(iter(found[key].values())))
            right.plot(cascades, [statistics.mean(acc[k] for acc in found[key].values())
                                  for k in cascades], marker="o", label=arm)
    left.set(title="All cascades in training", xlabel="Training budget (block-steps)",
             ylabel="Accuracy on cascades 2-4 (%)", ylim=(-2, 102))
    right.set(title=f"Cascades >= 2 never trained ({PRIMARY_BUDGET:,} block-steps)",
              xlabel="Cascade length", ylabel="Accuracy (%)", ylim=(-2, 102))
    left.legend(fontsize=8)
    right.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate_all(device) -> None:
    for answer_format in FORMATS:
        for regime in REGIMES:
            path = directory(answer_format, regime)
            if path.exists():
                for run in find_runs(path):
                    if not (run / "eval-test.json").exists():
                        evaluate_run(run, "test", device, TEST_PER_BUCKET)


def write_results() -> None:
    found = test_scores()
    (RESULTS / "analysis.md").write_text(analysis(found), encoding="utf-8")
    plot(found, RESULTS / "test.png")
    for answer_format in FORMATS:
        for regime in REGIMES:
            path = directory(answer_format, regime)
            if path.exists():
                rows = collect(path, "test")
                stem = f"test-{path.name}"
                write_csv(rows, RESULTS / f"{stem}.csv")
                (RESULTS / f"{stem}.md").write_text(table(rows) + "\n", encoding="utf-8")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    keep_awake()
    wait_for_experiment_2()
    device = resolve_device("cuda")

    log("Stage 1: learning rates per answer format (2x1, seed 0, validation)")
    choices = {}
    for answer_format in FORMATS:
        lr_runs = RUNS / f"lr-{answer_format}"
        sweep(base(answer_format, "seen"), lr_runs, [BLOCKS], [LOOPS], [LR_BUDGET], LRS, [0],
              device, log)
        scores, failed = final_scores(lr_runs, "validation")
        choices[answer_format] = select_learning_rates(scores)[(BLOCKS, LOOPS)]
        rows = collect(lr_runs, "validation")
        (RESULTS / f"lr-validation-{answer_format}.md").write_text(
            table(rows) + ("\n\nDiverged: " + ", ".join(failed) if failed else "") + "\n",
            encoding="utf-8")
    (RESULTS / "learning-rates.json").write_text(json.dumps(choices, indent=2) + "\n",
                                                encoding="utf-8")
    log("Chosen rates: " + ", ".join(f"{k}={v:g}" for k, v in choices.items()))

    log(f"Stage 2: primary runs at {PRIMARY_BUDGET:,} block-steps (seeds 1-5, both regimes)")
    for seed in SEEDS:
        for regime in REGIMES:
            for answer_format in FORMATS:
                sweep(base(answer_format, regime), directory(answer_format, regime), [BLOCKS],
                      [LOOPS], [PRIMARY_BUDGET], [choices[answer_format]], [seed], device, log)
        log(f"Seed {seed} complete")
    evaluate_all(device)
    write_results()
    log("Primary analysis written: results/experiment-3/analysis.md")

    log("Stage 3: other budgets, all cascades in training (seeds 1-5)")
    for seed in SEEDS:
        for answer_format in FORMATS:
            sweep(base(answer_format, "seen"), directory(answer_format, "seen"), [BLOCKS],
                  [LOOPS], OTHER_BUDGETS, [choices[answer_format]], [seed], device, log)
    evaluate_all(device)
    write_results()
    log("Secondary analysis written")

    log("Stage 4: exploratory (ripple breakdown, written-carry faithfulness)")
    parts = []
    for regime in REGIMES:
        for answer_format in FORMATS:
            path = directory(answer_format, regime)
            parts.append(f"## {answer_format}, {regime} cascades\n\n"
                         + ripple_breakdown(path, "test"))
            if answer_format == "carries":
                parts.append(faithfulness_table(path, "test", device, TEST_PER_BUCKET))
    (RESULTS / "exploratory.md").write_text("# Experiment 3: exploratory\n\n"
                                            + "\n".join(parts), encoding="utf-8")
    log("Done: results/experiment-3/analysis.md")


if __name__ == "__main__":
    main()
