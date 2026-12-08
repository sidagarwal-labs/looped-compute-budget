"""Exploratory breakdowns, outside the pre-registered decision rules.

- Ripple: splits each cascade bucket by how far a carry actually travels.
- Depth: accuracy when a trained model is run for other loop counts.
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Iterator

from loopbudget.data import evaluation_set

Arm = tuple[int, int, int]  # (budget, blocks, trained loops)


def _evaluations(runs: Path, name: str) -> Iterator[tuple[dict, dict]]:
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        if (run / "metrics.json").exists() and (run / name).exists():
            config = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["config"]
            yield config, json.loads((run / name).read_text(encoding="utf-8"))


def _arm_label(arm: Arm) -> str:
    return f"{arm[0]:,} | {arm[1]}x{arm[2]}"


def ripple_breakdown(runs: Path, split: str) -> str:
    """Mean accuracy (%) by (cascade, ripple) cell, with the problem count per cell."""
    accuracy: dict[Arm, dict[tuple[int, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[tuple[int, int], int] = {}
    problem_sets: dict[tuple[int, int, int], dict] = {}
    for config, report in _evaluations(runs, f"eval-{split}.json"):
        key = (config["digits"], report["per_bucket"], report["eval_seed"])
        if key not in problem_sets:
            problem_sets[key] = evaluation_set(split, *key)
        buckets = report["results"][str(config["loops"])]["buckets"]
        cells: dict[tuple[int, int], list[bool]] = defaultdict(list)
        for cascade, problems in problem_sets[key].items():
            for problem, outcome in zip(problems, buckets[str(cascade)]["outcomes"], strict=True):
                cells[(cascade, problem.ripple)].append(outcome == "1")
        arm = (config["budget"], config["blocks"], config["loops"])
        for cell, outcomes in cells.items():
            counts[cell] = len(outcomes)
            accuracy[arm][cell].append(100 * sum(outcomes) / len(outcomes))
    if not accuracy:
        return f"No eval-{split}.json files in {runs}\n"
    order = sorted(counts)
    lines = ["Mean accuracy (%) by cascade c and ripple r (columns a carry passes through):", "",
             "| Budget | Arm | " + " | ".join(f"c{c} r{r} (n={counts[(c, r)]})"
                                          for c, r in order) + " |",
             "| ---: | --- |" + " ---: |" * len(order)]
    for arm in sorted(accuracy):
        lines.append(f"| {_arm_label(arm)} | " + " | ".join(
            f"{statistics.mean(accuracy[arm][cell]):.1f}" if cell in accuracy[arm] else "-"
            for cell in order) + " |")
    return "\n".join(lines) + "\n"


def depth_table(runs: Path, split: str) -> str:
    """Accuracy at cascade 0 and on cascades >= 2 for each test-time loop count."""
    scores: dict[Arm, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for config, report in _evaluations(runs, f"eval-{split}-depth.json"):
        arm = (config["budget"], config["blocks"], config["loops"])
        for count, result in report["results"].items():
            buckets = {int(k): 100 * v["accuracy"] for k, v in result["buckets"].items()}
            hard = statistics.mean(v for k, v in buckets.items() if k >= 2)
            scores[arm][int(count)].append((buckets[0], hard))
    if not scores:
        return f"No eval-{split}-depth.json files in {runs}\n"
    counts = sorted({count for by_count in scores.values() for count in by_count})
    lines = ["Mean accuracy (%) at cascade 0 / cascades >= 2, by test-time loops:", "",
             "| Budget | Arm | " + " | ".join(f"{c} loops" for c in counts) + " |",
             "| ---: | --- |" + " ---: |" * len(counts)]
    for arm in sorted(scores):
        cells = []
        for count in counts:
            values = scores[arm].get(count)
            cells.append("-" if not values else
                         f"{statistics.mean(v[0] for v in values):.1f} / "
                         f"{statistics.mean(v[1] for v in values):.1f}")
        lines.append(f"| {_arm_label(arm)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
