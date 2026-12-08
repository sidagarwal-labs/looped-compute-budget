"""Run Experiment 5 end to end, exactly as fixed in docs/protocol-5.md.

Waits for Experiment 4, whose lr 1e-3 and 3e-3 runs it reuses, then shares the GPU with
Experiments 1-3. Restartable: finished runs are reused. Usage, from the repository root:

    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_5.py           # train, write
    .\\.venv\\Scripts\\python.exe scripts\\run_experiment_5.py --write   # rewrite results only
"""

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

from loopbudget.analysis import loop_slope, onset_steps, select_onset_rates  # noqa: E402
from loopbudget.train import TrainConfig, resolve_device, sweep  # noqa: E402
from run_experiment_1 import keep_awake  # noqa: E402
from run_experiment_4 import median_onset, steps_text  # noqa: E402

STEPS, EVALUATIONS, THRESHOLD = 6_000, 60, 0.9
BLOCKS, LOOPS = 2, [1, 2, 3, 4, 6]
NEW_RATES, EXP4_RATES = [5e-4, 2e-3], [1e-3, 3e-3]
GRID = sorted(NEW_RATES + EXP4_RATES)
EXTENSION = {GRID[0]: GRID[0] / 2, GRID[-1]: GRID[-1] * 2}
SEEDS = [1, 2, 3, 4, 5]
RUNS, EXP4_RUNS = ROOT / "runs" / "exp5", ROOT / "runs" / "exp4"
RESULTS = ROOT / "results" / "experiment-5"
LOG, EXP4_LOG = ROOT / "runs" / "exp5-pipeline.log", ROOT / "runs" / "exp4-pipeline.log"
BASE = TrainConfig(final_lr=1.0, evaluations=EVALUATIONS, stop_accuracy=THRESHOLD)


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


def wait_for_experiment_4() -> None:
    logged = False
    while not (EXP4_LOG.exists() and "Done:" in EXP4_LOG.read_text(encoding="utf-8")):
        if not logged:
            log("Waiting for Experiment 4 to finish")
            logged = True
        time.sleep(60)


def train_rates(rates: list[float], loops: list[int], device) -> None:
    for seed in SEEDS:
        for lr in rates:
            for count in loops:
                sweep(BASE, RUNS, [BLOCKS], [count], [STEPS * BLOCKS * count], [lr], [seed],
                      device, log)
        log(f"seed {seed} complete: lr {', '.join(f'{lr:g}' for lr in rates)}")


def all_onsets() -> dict:
    """Cascade-0 onsets, 2 blocks: Experiment 4 at 1e-3 and 3e-3, plus this experiment."""
    onsets = {key: value for key, value in onset_steps(EXP4_RUNS, THRESHOLD, 0).items()
              if key[0] == BLOCKS and key[2] in EXP4_RATES}
    if RUNS.exists():
        onsets.update(onset_steps(RUNS, THRESHOLD, 0))
    return onsets


def extensions(onsets: dict) -> dict[float, list[int]]:
    """Arms whose best rate on the base grid is at its edge get one more rate beyond it."""
    chosen = select_onset_rates({k: v for k, v in onsets.items() if k[2] in GRID}, STEPS)
    needed: dict[float, list[int]] = {}
    for (_, count), lr in chosen.items():
        if lr in EXTENSION:
            needed.setdefault(EXTENSION[lr], []).append(count)
    return needed


def rate_rows(onsets: dict, chosen: dict) -> list[str]:
    rates = sorted({lr for _, _, lr in onsets})
    lines = ["| Loops | " + " | ".join(f"lr {lr:g}" for lr in rates) + " | Selected |",
             "| ---: |" + " ---: |" * len(rates) + " ---: |"]
    for count in LOOPS:
        cells = []
        for lr in rates:
            by_seed = onsets.get((BLOCKS, count, lr))
            if not by_seed:
                cells.append("")
                continue
            reached = sum(v is not None for v in by_seed.values())
            text = f"{steps_text(median_onset(by_seed))} ({reached}/{len(by_seed)})"
            cells.append(f"**{text}**" if chosen.get((BLOCKS, count)) == lr else text)
        best = chosen.get((BLOCKS, count))
        lines.append(f"| {count} | " + " | ".join(cells) + f" | {'' if best is None else f'{best:g}'} |")
    return lines


def slope_line(name: str, arms: dict) -> list[str]:
    try:
        r = loop_slope(arms, STEPS)
    except ValueError as error:
        return [f"- {name}: not enough runs ({error})."]
    never = ", ".join(f"{k} loops: {v}" for k, v in r["censored"].items() if v) or "none"
    return [f"- {name}: b = {r['mean']:+.2f}, 95% interval [{r['low']:+.2f}, {r['high']:+.2f}], "
            f"{len(r['seeds'])} seeds, never reached: {never}. Shape: {r['shape']}. "
            f"Verdict: **{r['verdict']}**.",
            "  - Per seed: " + ", ".join(f"seed {s}: {b:+.2f}"
                                         for s, b in zip(r["seeds"], r["slopes"]))]


def oracle(onsets: dict) -> dict[int, dict[int, int | None]]:
    """Exploratory: per seed and arm, the fastest onset over all rates tried."""
    found: dict[int, dict[int, int | None]] = {}
    for (_, count, _), by_seed in onsets.items():
        for seed, value in by_seed.items():
            current = found.setdefault(count, {}).get(seed)
            if seed not in found[count] or (value is not None
                                            and (current is None or value < current)):
                found[count][seed] = value
    return found


def plot(onsets: dict, chosen: dict, path: Path) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    clip = lambda v: STEPS * 1.15 if v is None or v == math.inf else v
    for lr in sorted({lr for _, _, lr in onsets}):
        counts = [c for c in LOOPS if (BLOCKS, c, lr) in onsets]
        left.plot(counts, [clip(median_onset(onsets[(BLOCKS, c, lr)])) for c in counts],
                  marker="o", alpha=0.6, label=f"lr {lr:g}")
    counts = [c for c in LOOPS if (BLOCKS, c) in chosen]
    best = [onsets[(BLOCKS, c, chosen[(BLOCKS, c)])] for c in counts]
    left.plot(counts, [clip(median_onset(b)) for b in best], "k-", lw=2.5, alpha=0.4,
              label="best rate per arm")
    left.axhline(STEPS, color="grey", lw=0.8)
    left.set(xscale="log", yscale="log", xlabel="Loops", ylabel="Optimizer steps to onset (median)",
             title="Onset by learning rate (above grey line: never)")
    for count, by_seed in zip(counts, best):
        values = [clip(v) * BLOCKS * count for v in by_seed.values()]
        right.scatter([count] * len(values), values, color="C0", alpha=0.4)
    if counts:
        medians = [clip(median_onset(b)) * BLOCKS * c for c, b in zip(counts, best)]
        right.plot(counts, medians, "C0o-", label="median, best rate per arm")
        anchor = medians[0]
        right.plot([1, 6], [anchor, anchor * 6], "k:", lw=1, label="b = 0: steps fixed")
        right.plot([1, 6], [anchor, anchor], "k--", lw=1, label="b = -1: compute fixed")
    right.set(xscale="log", yscale="log", xlabel="Loops", ylabel="Block-steps to onset",
              title="Training compute to onset at each arm's best rate")
    for axis in (left, right):
        axis.set_xticks(LOOPS)
        axis.set_xticklabels([str(c) for c in LOOPS])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def write_results() -> None:
    onsets = all_onsets()
    chosen = select_onset_rates(onsets, STEPS)
    at_best = {count: onsets[(BLOCKS, count, chosen[(BLOCKS, count)])]
               for count in LOOPS if (BLOCKS, count) in chosen}
    lines = ["# Experiment 5: learning onset at each arm's best learning rate", "",
             f"2 blocks, loops {', '.join(map(str, LOOPS))}; {STEPS:,} optimizer steps at a "
             "constant rate after warmup, validated every "
             f"{STEPS // EVALUATIONS} steps, stopped at onset (cascade-0 validation accuracy >= "
             f"{100 * THRESHOLD:g}%). Rates 1e-3 and 3e-3 are the Experiment 4 runs. Each arm "
             "uses the rate with the lowest median onset over seeds 1-5; never reached counts "
             f"as {STEPS:,}. H7 is supported if the 95% interval of b lies above -0.3, rejected "
             "if it lies below -0.7 (docs/protocol-5.md).", "",
             "## Median steps to onset (seeds reaching), selected rate in bold", ""]
    lines += rate_rows(onsets, chosen)
    lines += ["", "## H7: slope b of log(onset steps) on log(loops), best rate per arm", ""]
    lines += slope_line("H7", at_best)
    if len(at_best) > 1:
        x = [math.log(c) for c in at_best]
        rate_slope = statistics.linear_regression(
            x, [math.log(chosen[(BLOCKS, c)]) for c in at_best]).slope
        lines += ["", "## Secondary", "",
                  f"- Slope of log(selected rate) on log(loops): {rate_slope:+.2f} (descriptive; "
                  "coarse grid).",
                  "- Median block-steps to onset at the selected rate: " + ", ".join(
                      f"{c} loop{'s' if c > 1 else ''}: {steps_text(median_onset(b) * BLOCKS * c)}"
                      for c, b in at_best.items()) + "."]
    lines += ["", "## Exploratory: fastest rate per seed and arm", "",
              "Picks the minimum over rates for every run, so it favours noisier arms.", ""]
    lines += slope_line("Oracle slope", oracle(onsets))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(onsets, chosen, RESULTS / "onset.png")


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if "--write" in sys.argv:
        write_results()
        return
    keep_awake()
    wait_for_experiment_4()
    device = resolve_device("cuda")
    log(f"Stage 1: lr {', '.join(f'{lr:g}' for lr in NEW_RATES)}, seeds 1-5, loops "
        f"{', '.join(map(str, LOOPS))}, stop at onset")
    train_rates(NEW_RATES, LOOPS, device)
    write_results()
    for lr, loops in extensions(all_onsets()).items():
        log(f"Stage 2: best rate at the grid edge for loops {loops}; adding lr {lr:g}")
        train_rates([lr], loops, device)
    write_results()
    log("Done: results/experiment-5/analysis.md")


if __name__ == "__main__":
    main()
