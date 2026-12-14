"""Post hoc robustness checks for Experiment 11 (exploratory; not part of the registered rules).

Reads results/experiment-11/runs.csv and cells.csv and writes robustness.md next to them.
Usage: python scripts/exp11_robustness.py
"""

from collections import defaultdict
import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loopbudget.isoflop import log_slope, optimal_loops  # noqa: E402

RESULTS = ROOT / "results" / "experiment-11"
BUDGETS = [24_000, 48_000, 96_000, 192_000, 384_000]
GRID_RATES = ["0.001", "0.003", "0.006"]


def _read(name: str) -> list[dict]:
    with (RESULTS / name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _optimum_text(optimum: tuple[float, bool]) -> str:
    return f"{optimum[0]:.2f}" + ("" if optimum[1] else " (edge)")


def _grid_and_local_optima(values: dict[tuple[int, int], float]) -> tuple[list[float], list[float]]:
    """Best measured loop count, and the vertex of a parabola through it and its two neighbours."""
    grid, local = [], []
    for budget in BUDGETS:
        loops = sorted(count for count, b in values if b == budget)
        best = min(range(len(loops)), key=lambda i: values[(loops[i], budget)])
        grid.append(float(loops[best]))
        if best in (0, len(loops) - 1):
            local.append(float(loops[best]))
            continue
        x = [math.log2(count) for count in loops[best - 1:best + 2]]
        y = [values[(count, budget)] for count in loops[best - 1:best + 2]]
        a, b, _ = np.polyfit(x, y, 2)
        local.append(2.0 ** (-b / (2 * a)))
    return grid, local


def report() -> str:
    runs = [r for r in _read("runs.csv") if r["status"] == "done"]
    cells = _read("cells.csv")
    log_loss = {(int(c["loops"]), int(c["budget"])): float(c["log_hard_loss"]) for c in cells}
    accuracy = {(int(c["loops"]), int(c["budget"])): float(c["hard_accuracy"]) for c in cells}
    pooled = optimal_loops(log_loss)
    best = [pooled[b][0] for b in BUDGETS]
    lines = ["# Experiment 11: post hoc robustness checks", "",
             "**Exploratory.** These checks were chosen after the registered analysis "
             "([analysis.md](analysis.md)) had been read. They use the same test results and the "
             "same optimum rule (quadratic in log2 loops, grid edge otherwise), and only ask whether "
             "the registered exponent depends on one rate, one budget or the edge values.", "",
             "## Optimal loop count at each fixed learning rate", "",
             "No rate selection: each cell is the mean over both seeds of log test hard loss at "
             "one grid rate.", "",
             "| Rate | " + " | ".join(f"{b:,}" for b in BUDGETS) + " | Exponent |",
             "| ---: |" + " ---: |" * (len(BUDGETS) + 1)]
    for rate in GRID_RATES:
        values = defaultdict(list)
        for run in runs:
            if run["lr"] == rate:
                values[(int(run["loops"]), int(run["budget"]))].append(math.log(float(run["test_hard_loss"])))
        optimum = optimal_loops({key: float(np.mean(v)) for key, v in values.items()})
        slope = log_slope(BUDGETS, [optimum[b][0] for b in BUDGETS])
        lines.append(f"| {rate} | " + " | ".join(_optimum_text(optimum[b]) for b in BUDGETS)
                     + f" | {slope:+.3f} |")
    lines += ["", "## Exponent under alternative fits", "",
              "| Fit | Exponent |", "| --- | ---: |",
              f"| Registered: all five budgets, selected rates | {log_slope(BUDGETS, best):+.3f} |",
              f"| Budgets with an interior optimum only ({BUDGETS[2]:,}-{BUDGETS[-1]:,}) "
              f"| {log_slope(BUDGETS[2:], best[2:]):+.3f} |"]
    for i, budget in enumerate(BUDGETS):
        keep = [j for j in range(len(BUDGETS)) if j != i]
        lines.append(f"| Without the {budget:,} budget "
                     f"| {log_slope([BUDGETS[j] for j in keep], [best[j] for j in keep]):+.3f} |")
    lines += ["", "## How much of the growth comes from interpolation", "",
              "The registered optimum is the vertex of a quadratic through all four loop counts. "
              "Below, the best measured loop count (no fit) and the vertex of a parabola through "
              "only the best measured count and its two neighbours, at the selected rates.", "",
              "| Series | Optimum | " + " | ".join(f"{b:,}" for b in BUDGETS) + " | Exponent |",
              "| --- | --- |" + " ---: |" * (len(BUDGETS) + 1)]
    for label, column in [("Both seeds", "log_hard_loss"), ("Seed 501", "log_loss_s501"),
                          ("Seed 502", "log_loss_s502")]:
        values = {(int(c["loops"]), int(c["budget"])): float(c[column]) for c in cells}
        for name, optimum in zip(["best measured", "local parabola"], _grid_and_local_optima(values)):
            lines.append(f"| {label} | {name} | " + " | ".join(f"{v:.2f}" for v in optimum)
                         + f" | {log_slope(BUDGETS, optimum):+.3f} |")
    updates = [b / (2 * loops) for b, loops in zip(BUDGETS, best)]
    lines += ["", "## How the optimum splits compute", "",
              "Block-steps = 2 x loops x updates, so the two exponents below sum to one.", "",
              "| Block-steps | L* | Updates at L* |", "| ---: | ---: | ---: |"]
    lines += [f"| {b:,} | {loops:.2f} | {u:,.0f} |" for b, loops, u in zip(BUDGETS, best, updates)]
    lines += ["", f"L* ~ compute^{log_slope(BUDGETS, best):.3f}; updates at L* ~ "
              f"compute^{log_slope(BUDGETS, updates):.3f}.", "",
              "## Equal optimizer updates, different loop counts", "",
              "Cells on the same lattice column: same updates and batch, so the same number of "
              "training examples; more loops cost proportionally more compute. Each cell uses its "
              "own selected rate. Geometric-mean hard loss / mean hard accuracy (%).", ""]
    by_updates: dict[int, dict[int, str]] = defaultdict(dict)
    for (loops, budget), value in log_loss.items():
        by_updates[budget // (2 * loops)][loops] = f"{math.exp(value):.3f} / {accuracy[(loops, budget)]:.1f}"
    loop_counts = sorted({loops for loops, _ in log_loss})
    lines += ["| Updates | " + " | ".join(f"{n} loop{'s' if n > 1 else ''}" for n in loop_counts) + " |",
              "| ---: |" + " --- |" * len(loop_counts)]
    for count in sorted(by_updates):
        if len(by_updates[count]) > 1:
            lines.append(f"| {count:,} | " + " | ".join(by_updates[count].get(n, "") for n in loop_counts) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    (RESULTS / "robustness.md").write_text(report(), encoding="utf-8")
    print(f"wrote {RESULTS / 'robustness.md'}")


if __name__ == "__main__":
    main()
