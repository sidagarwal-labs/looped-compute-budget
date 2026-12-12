"""Cross-experiment synthesis of final test-split runs (docs/scaling-analysis.md).

    python scripts/analyze_scaling.py collect   # needs the local runs/ directory
    python scripts/analyze_scaling.py plot      # needs only results/scaling/runs.csv

Descriptive only: no pooling across tasks, schedules, or rates, and no fitted scaling law.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loopbudget.scaling import (analysis_report, cells, collect_experiment_3,  # noqa: E402
                                collect_runs, read_runs, write_cells, write_runs)
from loopbudget.scaling_plots import (plot_compute, plot_loops, plot_parameters,  # noqa: E402
                                      plot_representation)

OUTPUT = ROOT / "results" / "scaling"


def collect() -> None:
    rows = collect_runs(ROOT)
    rows += collect_experiment_3(ROOT, rows)
    write_runs(rows, OUTPUT / "runs.csv")
    write_cells(cells(rows), OUTPUT / "cells.csv")
    print(f"{len(rows)} runs, {len(cells(rows))} cells -> {OUTPUT}")


def plot() -> None:
    rows = read_runs(OUTPUT / "runs.csv")
    plot_loops(rows, OUTPUT / "loops.png")
    plot_compute(rows, OUTPUT / "compute.png")
    plot_parameters(rows, OUTPUT / "parameters.png")
    plot_representation(rows, OUTPUT / "representation.png")
    (OUTPUT / "analysis.md").write_text(analysis_report(rows), encoding="utf-8")
    print(f"figures and analysis.md -> {OUTPUT}")


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "collect":
        collect()
    elif command == "plot":
        plot()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
