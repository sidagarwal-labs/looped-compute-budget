"""Run Experiment 4 end to end, exactly as fixed in docs/protocol-4.md.

Starts at once and shares the GPU with Experiments 1-3; that changes wall-clock times only.
Restartable: finished runs and evaluations are reused. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_4.py           # train, evaluate, write
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_4.py --write   # rewrite results only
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
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.analysis import (arm_scores, compare_arms, final_scores, loop_slope,  # noqa: E402
                                 onset_steps)
from loopbudget.report import collect, table, write_csv  # noqa: E402
from loopbudget.train import TrainConfig, evaluate_run, find_runs, resolve_device, sweep  # noqa: E402
from run_experiment_1 import keep_awake  # noqa: E402

STEPS, EVALUATIONS = 6_000, 60
ARMS = [(2, 1), (2, 2), (2, 3), (2, 4), (2, 6), (6, 1)]
PRIMARY_LR, SECONDARY_LR = 1e-3, 3e-3
SEEDS = [1, 2, 3, 4, 5]
THRESHOLD, CASCADES = 0.9, (0, 1, 2, 3, 4)
TEST_PER_BUCKET = 400
RUNS, RESULTS = ROOT / "runs" / "exp4", ROOT / "results" / "experiment-4"
EXP1_RUNS, LOG = ROOT / "runs" / "exp1", ROOT / "runs" / "exp4-pipeline.log"
BASE = TrainConfig(final_lr=1.0, evaluations=EVALUATIONS)


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def train_stage(lr: float, device) -> None:
    for seed in SEEDS:
        for blocks, loops in ARMS:
            sweep(BASE, RUNS, [blocks], [loops], [STEPS * blocks * loops], [lr], [seed], device,
                  log)
        log(f"lr {lr:g}: seed {seed} complete")


def evaluate_all(device) -> None:
    for run in find_runs(RUNS):
        if not (run / "eval-test.json").exists():
            evaluate_run(run, "test", device, TEST_PER_BUCKET)


def median_onset(by_seed: dict[int, int | None]) -> float:
    """Median over seeds; a seed that never reaches the threshold counts as infinite."""
    return statistics.median(math.inf if v is None else v for v in by_seed.values())


def steps_text(value: float | None) -> str:
    return "never" if value is None else f">{STEPS:,}" if value == math.inf else f"{value:,.0f}"


def looped(onsets: dict, lr: float) -> dict[int, dict[int, int | None]]:
    return {loops: onsets[(2, loops, lr)] for blocks, loops in ARMS
            if blocks == 2 and (2, loops, lr) in onsets}


def histories(lr: float) -> dict[tuple[int, int], list[list[tuple[int, float]]]]:
    """Cascade-0 validation accuracy at every checkpoint, per arm and seed."""
    found: dict[tuple[int, int], list[list[tuple[int, float]]]] = {}
    for run in find_runs(RUNS):
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config = metrics["config"]
        if config["lr"] == lr:
            found.setdefault((config["blocks"], config["loops"]), []).append(
                [(h["step"], 100 * h["validation"]["0"]) for h in metrics["history"]])
    return found


def slope_rows(by_cascade: dict[int, dict]) -> tuple[list[str], list[str]]:
    lines = ["| Rule | Measure | LR | Mean slope b | 95% interval | Seeds | Never reached "
             "(by loops) | Shape | Verdict |",
             "| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- |"]
    per_seed = []
    for lr in (PRIMARY_LR, SECONDARY_LR):
        for cascade in CASCADES:
            arms = looped(by_cascade[cascade], lr)
            try:
                r = loop_slope(arms, STEPS)
            except ValueError:
                continue
            rule = "H6" if (lr, cascade) == (PRIMARY_LR, 0) else "secondary"
            never = ", ".join(f"{k}: {v}" for k, v in r["censored"].items() if v) or "none"
            lines.append(f"| {rule} | cascade {cascade} >= {100 * THRESHOLD:g}% | {lr:g} | "
                         f"{r['mean']:+.2f} | [{r['low']:+.2f}, {r['high']:+.2f}] | "
                         f"{len(r['seeds'])} | {never} | {r['shape']} | {r['verdict']} |")
            if rule == "H6":
                per_seed.append("- H6 slope per seed: " + ", ".join(
                    f"seed {s}: {b:+.2f}" for s, b in zip(r["seeds"], r["slopes"])))
    return lines, per_seed


def onset_rows(onsets: dict, lr: float) -> list[str]:
    lines = ["| Arm | Seeds reaching | Median steps | Median block-steps | Steps per seed |",
             "| --- | ---: | ---: | ---: | --- |"]
    for blocks, loops in ARMS:
        by_seed = onsets.get((blocks, loops, lr))
        if not by_seed:
            continue
        median = median_onset(by_seed)
        reached = sum(v is not None for v in by_seed.values())
        lines.append(f"| {blocks}x{loops} | {reached}/{len(by_seed)} | {steps_text(median)} | "
                     + (f">{STEPS * blocks * loops:,}" if median == math.inf
                        else f"{median * blocks * loops:,.0f}") + " | "
                     + ", ".join(steps_text(by_seed[s]) for s in sorted(by_seed)) + " |")
    return lines


def untied_rows(onsets: dict) -> list[str]:
    lines = []
    for lr in (PRIMARY_LR, SECONDARY_LR):
        unique, shared = onsets.get((6, 1, lr), {}), onsets.get((2, 3, lr), {})
        seeds = sorted(set(unique) & set(shared))
        if seeds:
            lines.append(f"- lr {lr:g}, steps to cascade-0 onset, 6x1 / 2x3 per seed: " + ", ".join(
                f"seed {s}: {steps_text(unique[s])} / {steps_text(shared[s])}" for s in seeds))
    return lines


def equal_steps_rows() -> list[str]:
    lines = ["| LR | Candidate - baseline | Gap, cascades 2-4 | Seeds > 0 | Gap, cascade 0 "
             "| Verdict |", "| ---: | --- | ---: | ---: | ---: | --- |"]
    scores, _ = final_scores(RUNS, "test")
    for lr in (PRIMARY_LR, SECONDARY_LR):
        at_lr = {key: value for key, value in scores.items() if key[3] == lr}
        arm = lambda b, l: arm_scores(at_lr, STEPS * b * l, b, l)
        pairs = [((2, loops), (2, 1)) for _, loops in ARMS[1:5]] + [((6, 1), (2, 3))]
        for candidate, baseline in pairs:
            try:
                r = compare_arms(arm(*candidate), arm(*baseline))
            except ValueError:
                continue
            lines.append(f"| {lr:g} | {candidate[0]}x{candidate[1]} - {baseline[0]}x{baseline[1]} "
                         f"| {r['mean']:+.1f} | {r['agreeing']}/{len(r['seeds'])} | "
                         f"{r['easy_gap']:+.1f} | {r['verdict']} |")
    for lr in (PRIMARY_LR, SECONDARY_LR):
        rows = [(b, l, scores[(STEPS * b * l, b, l, lr)]) for b, l in ARMS
                if (STEPS * b * l, b, l, lr) in scores]
        if rows:
            lines += ["", f"Mean test accuracy (%), lr {lr:g}:", "",
                      "| Arm | Seeds | " + " | ".join(f"cascade {k}" for k in CASCADES) + " |",
                      "| --- | ---: |" + " ---: |" * len(CASCADES)]
            for b, l, by_seed in rows:
                lines.append(f"| {b}x{l} | {len(by_seed)} | " + " | ".join(
                    f"{statistics.mean(acc[k] for acc in by_seed.values()):.1f}" for k in CASCADES)
                    + " |")
    return lines


def experiment_1_rows(onsets: dict) -> list[str]:
    """Exploratory: does 'steps >= median onset' predict which Experiment 1 runs learned?"""
    if not EXP1_RUNS.exists():
        return ["Experiment 1 runs not found."]
    scores, _ = final_scores(EXP1_RUNS, "validation")
    lines = ["| Exp 1 arm | Budget | LR | Steps | Exp 4 median onset at that LR | Predicted "
             "| Exp 1 seeds with final cascade-0 >= 90% |",
             "| --- | ---: | ---: | ---: | ---: | --- | ---: |"]
    for (budget, blocks, loops, lr), by_seed in sorted(scores.items()):
        if (blocks, loops, lr) not in onsets:
            continue
        steps = TrainConfig(blocks=blocks, loops=loops, budget=budget, evaluations=1).steps
        median = median_onset(onsets[(blocks, loops, lr)])
        learned = sum(acc[0] >= 100 * THRESHOLD for acc in by_seed.values())
        lines.append(f"| {blocks}x{loops} | {budget:,} | {lr:g} | {steps:,} | "
                     f"{steps_text(median)} | {'learns' if steps >= median else 'not yet'} | "
                     f"{learned}/{len(by_seed)} |")
    return lines


def plot(onsets: dict, path: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for lr, marker in ((PRIMARY_LR, "o"), (SECONDARY_LR, "s")):
        arms = looped(onsets, lr)
        if not arms:
            continue
        counts = sorted(arms)
        clip = lambda v: STEPS * 1.15 if v is None or v == math.inf else v
        line = left.plot(counts, [clip(median_onset(arms[c])) for c in counts], marker=marker,
                         label=f"2 blocks, lr {lr:g} (median)")[0]
        for count in counts:
            values = [clip(v) for v in arms[count].values()]
            left.scatter([count] * len(values), values, marker=marker, alpha=0.3,
                         color=line.get_color())
        if (6, 1, lr) in onsets:
            left.scatter([3], [clip(median_onset(onsets[(6, 1, lr)]))], marker="x", s=60,
                         color=line.get_color(), label=f"6x1 untied, lr {lr:g} (at 6 applications)")
    if (2, 1, PRIMARY_LR) in onsets and median_onset(onsets[(2, 1, PRIMARY_LR)]) < math.inf:
        anchor = median_onset(onsets[(2, 1, PRIMARY_LR)])
        left.plot([1, 6], [anchor, anchor], "k:", lw=1, label="b = 0: steps fixed")
        left.plot([1, 6], [anchor, anchor / 6], "k--", lw=1, label="b = -1: compute fixed")
    left.axhline(STEPS, color="grey", lw=0.8)
    left.set(xscale="log", yscale="log", xlabel="Loops", ylabel="Optimizer steps to onset",
             title=f"Onset: cascade-0 accuracy >= {100 * THRESHOLD:g}% (above line: never)")
    left.set_xticks([1, 2, 3, 4, 6])
    left.set_xticklabels(["1", "2", "3", "4", "6"])
    left.xaxis.set_minor_formatter(NullFormatter())
    left.legend(fontsize=7)
    for (blocks, loops), seeds in sorted(histories(PRIMARY_LR).items()):
        steps = [step for step, _ in seeds[0]]
        right.plot(steps, [statistics.mean(seed[i][1] for seed in seeds)
                           for i in range(len(steps))], label=f"{blocks}x{loops}")
    right.set(xlabel="Optimizer step", ylabel="Cascade-0 validation accuracy (%)",
              title=f"Mean over seeds, lr {PRIMARY_LR:g}", ylim=(-2, 102))
    right.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_results() -> None:
    by_cascade = {k: onset_steps(RUNS, THRESHOLD, k) for k in CASCADES}
    onsets = by_cascade[0]
    slopes, per_seed = slope_rows(by_cascade)
    lines = ["# Experiment 4: learning onset versus loops", "",
             f"Every arm trains for {STEPS:,} optimizer steps at a constant learning rate after "
             f"warmup, validated every {STEPS // EVALUATIONS} steps. Onset = first validation "
             f"checkpoint with accuracy >= {100 * THRESHOLD:g}% on one cascade. Slope b fitted per "
             "seed: log(onset steps) on log(loops), 2 blocks, loops 1-6; never reached counts as "
             f"{STEPS:,}. H6 supported if the 95% interval of b lies above -0.3, rejected if it "
             "lies below -0.7 (docs/protocol-4.md).", ""] + slopes + [""] + per_seed
    for lr in (PRIMARY_LR, SECONDARY_LR):
        if any(key[2] == lr for key in onsets):
            lines += ["", f"## Cascade-0 onset, lr {lr:g}", ""] + onset_rows(onsets, lr)
    lines += ["", "## Untied depth (secondary)", ""] + untied_rows(onsets)
    if any((run / "eval-test.json").exists() for run in find_runs(RUNS)):
        lines += ["", "## Equal optimizer steps, test split (secondary)", "",
                  "Same rule as protocol-3: mean gap >= 5 points and > 0 in at least 4 of 5 "
                  "seeds. Looped arms use more compute here.", ""] + equal_steps_rows()
    lines += ["", "## Exploratory: Experiment 1 runs predicted from onset steps", "",
              "Experiment 1 uses a cosine schedule, so this is a rough check.", ""]
    lines += experiment_1_rows(onsets)
    (RESULTS / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(onsets, RESULTS / "onset.png")
    rows = collect(RUNS, "test") if any((r / "eval-test.json").exists()
                                        for r in find_runs(RUNS)) else []
    if rows:
        write_csv(rows, RESULTS / "test.csv")
        (RESULTS / "test.md").write_text(table(rows) + "\n", encoding="utf-8")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if "--write" in sys.argv:
        write_results()
        return
    keep_awake()
    device = resolve_device("cuda")
    log(f"Stage 1: primary, lr {PRIMARY_LR:g}, seeds 1-5, {STEPS:,} steps per arm")
    train_stage(PRIMARY_LR, device)
    evaluate_all(device)
    write_results()
    log("Primary analysis written: results/experiment-4/analysis.md")
    log(f"Stage 2: secondary, lr {SECONDARY_LR:g}, seeds 1-5")
    train_stage(SECONDARY_LR, device)
    evaluate_all(device)
    write_results()
    log("Done: results/experiment-4/analysis.md")


if __name__ == "__main__":
    main()
