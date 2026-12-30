"""Collect finished runs into a CSV, a seed-averaged table, and a plot."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

from loopbudget.train import find_runs


FIELDS = ["run", "split", "blocks", "loops", "eval_loops", "budget", "steps", "lr",
          "init_seed", "data_seed", "parameters", "approx_training_flops", "train_seconds",
          "cascade", "n", "correct", "accuracy", "width", "heads", "digits",
          "train_pool_size", "answer_format", "cuda_graph", "sampled_examples"]


def collect(path: Path, split: str) -> list[dict]:
    """One row per run, evaluated loop count, and cascade bucket."""
    rows = []
    for run in find_runs(path):
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config = metrics["config"]
        if split == "validation":
            results = {str(config["loops"]): metrics["validation"]}
        else:
            report = run / f"eval-{split}.json"
            if not report.exists():
                raise FileNotFoundError(f"{report} is missing; run the evaluate command first")
            results = json.loads(report.read_text(encoding="utf-8"))["results"]
        for eval_loops, result in results.items():
            for cascade, score in result["buckets"].items():
                rows.append({
                    "run": run.name, "split": split, "blocks": config["blocks"],
                    "loops": config["loops"], "eval_loops": int(eval_loops),
                    "budget": config["budget"], "steps": metrics["steps"], "lr": config["lr"],
                    "init_seed": config["init_seed"], "data_seed": config["data_seed"],
                    "parameters": metrics["parameters"],
                    "width": config["width"], "heads": config["heads"], "digits": config["digits"],
                    "train_pool_size": config.get("train_pool_size", 0),
                    **{k: config[k] for k in ("placement", "hard_mix", "hard_percent") if k in config},
                    "answer_format": config.get("answer_format", "plain"),
                    "cuda_graph": config.get("cuda_graph", False),
                    "sampled_examples": metrics.get(
                        "sampled_examples", metrics["history"][-1]["step"] * config["batch_size"]),
                    "approx_training_flops": metrics["approx_training_flops"],
                    "train_seconds": round(metrics["train_seconds"], 2),
                    "cascade": int(cascade), "n": score["n"], "correct": score["correct"],
                    "accuracy": score["accuracy"]})
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        extra = [k for k in ("placement", "hard_mix", "hard_percent") if any(k in row for row in rows)]
        writer = csv.DictWriter(file, fieldnames=FIELDS + extra)
        writer.writeheader()
        writer.writerows(rows)


def _setting(row: dict) -> tuple:
    return (row["width"], row["heads"], row["digits"], row.get("train_pool_size", 0),
            row.get("answer_format", "plain"), row.get("cuda_graph", False),
            row.get("placement", "whole"), row.get("hard_mix", False), row.get("hard_percent", -1))


def _setting_label(setting: tuple) -> str:
    width, heads, digits, pool, answer_format, graph, placement, hard_mix, percent = setting
    data = f"pool {pool:,}" if pool else "25% hard mix" if hard_mix else "online"
    if percent >= 0:
        data = f"{percent}% hard mix"
    mode = "graph" if graph else "eager"
    suffix = "" if placement == "whole" else f", {placement} half"
    task = f"d{digits}" if digits else "32-node walk"
    return f"w{width} h{heads} {task}, {data}, {answer_format}, {mode}{suffix}"


def _grouped(rows: list[dict]) -> dict[tuple, dict[int, list[float]]]:
    groups: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["budget"], row["blocks"], row["loops"], row["eval_loops"], row["lr"],
               _setting(row))
        groups[key][row["cascade"]].append(row["accuracy"])
    return groups


def table(rows: list[dict]) -> str:
    """Markdown table: mean accuracy (%) ± standard deviation across seeds.

    `macro` is the mean over cascade lengths, the learning-rate selection criterion."""
    groups = _grouped(rows)
    cascades = sorted({row["cascade"] for row in rows})
    label = "hops" if all(row["digits"] == 0 for row in rows) else "cascade"
    if label == "cascade" and any(row["digits"] == 0 for row in rows):
        raise ValueError("Summarize addition and pointer runs separately")
    lines = ["| budget | blocks x loops | eval loops | lr | seeds | setup | "
             + " | ".join(f"{label} {c}" for c in cascades) + " | macro |",
             "|" + " --- |" * (7 + len(cascades))]
    for (budget, blocks, loops, eval_loops, lr, setting), by_cascade in sorted(groups.items()):
        cells = []
        for cascade in cascades:
            values = [100 * v for v in by_cascade.get(cascade, [])]
            spread = f" ± {statistics.stdev(values):.1f}" if len(values) > 1 else ""
            cells.append(f"{statistics.mean(values):.1f}{spread}" if values else "")
        macro = statistics.mean(100 * statistics.mean(v) for v in by_cascade.values())
        seeds = max(len(v) for v in by_cascade.values())
        lines.append(f"| {budget:,} | {blocks} x {loops} | {eval_loops} | {lr:g} | {seeds} | "
                     + _setting_label(setting) + " | " + " | ".join(cells) + f" | {macro:.1f} |")
    return "\n".join(lines)


def plot(rows: list[dict], output: Path) -> None:
    """Accuracy against cascade length, one panel per budget, one line per model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = _grouped([row for row in rows if row["eval_loops"] == row["loops"]])
    budgets = sorted({key[0] for key in groups})
    several_lrs = len({key[4] for key in groups}) > 1
    several_settings = len({key[5] for key in groups}) > 1
    figure, axes = plt.subplots(1, len(budgets), figsize=(4.5 * len(budgets), 3.8),
                                sharey=True, squeeze=False)
    for axis, budget in zip(axes[0], budgets):
        for (key_budget, blocks, loops, _, lr, setting), by_cascade in sorted(groups.items()):
            if key_budget != budget:
                continue
            cascades = sorted(by_cascade)
            means = [100 * statistics.mean(by_cascade[c]) for c in cascades]
            errors = [100 * statistics.stdev(by_cascade[c]) if len(by_cascade[c]) > 1 else 0
                      for c in cascades]
            label = f"{blocks} blocks x {loops} loop{'s' if loops != 1 else ''}" + (f", lr {lr:g}" if several_lrs else "")
            if several_settings or setting[-3:] != ("whole", False, -1) or not setting[2]:
                label += ", " + _setting_label(setting)
            axis.errorbar(cascades, means, yerr=errors, marker="o", capsize=3, label=label)
        axis.set_title(f"Budget {budget:,} block-steps")
        axis.set_xlabel("Carry cascade length" if rows[0]["digits"] else "Pointer hops")
        axis.grid(True, alpha=0.3)
    axes[0][0].set_ylabel("Exact-answer accuracy (%)")
    axes[0][0].set_ylim(-3, 103)
    axes[0][-1].legend(fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def plot_curves(path: Path, output: Path) -> None:
    """Validation accuracy against block-steps, mean over seeds; one column per budget.

    Top row: cascade 0. Bottom row: mean of cascades >= 2. Diverged runs are left out."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves: dict[tuple, list[list[dict]]] = defaultdict(list)
    for run in find_runs(path):
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config = metrics["config"]
        key = (config["budget"], config["blocks"], config["loops"], config["lr"], _setting(config))
        curves[key].append(metrics["history"])
    tasks = {bool(key[4][2]) for key in curves}
    if len(tasks) != 1:
        raise ValueError("Plot addition and pointer runs separately")
    addition = tasks.pop()
    budgets = sorted({key[0] for key in curves})
    several_lrs = len({key[3] for key in curves}) > 1
    several_settings = len({key[4] for key in curves}) > 1
    arms = sorted({(blocks, loops, setting) for _, blocks, loops, _, setting in curves})
    colors = {arm: plt.cm.tab10(index % 10) for index, arm in enumerate(arms)}
    styles = {lr: ("-", "--", ":", "-.")[index % 4]
              for index, lr in enumerate(sorted({key[3] for key in curves}))}
    figure, axes = plt.subplots(2, len(budgets), figsize=(max(6.5, 4.5 * len(budgets)), 7),
                                sharey=True, squeeze=False)
    for column, budget in enumerate(budgets):
        for (key_budget, blocks, loops, lr, setting), histories in sorted(curves.items()):
            if key_budget != budget:
                continue
            points = range(min(len(history) for history in histories))
            x = [histories[0][i]["block_steps"] for i in points]
            easy = [100 * statistics.mean(h[i]["validation"]["0" if addition else "1"] for h in histories)
                    for i in points]
            hard = [100 * statistics.mean(
                        statistics.mean(v for k, v in h[i]["validation"].items() if int(k) >= 2)
                        for h in histories) for i in points]
            label = f"{blocks}x{loops} ({len(histories)} seeds)" + (f", lr {lr:g}" if several_lrs else "")
            if several_settings or setting[-3:] != ("whole", False, -1) or not addition:
                label += ", " + _setting_label(setting)
            style = {"color": colors[(blocks, loops, setting)], "linestyle": styles[lr],
                     "marker": "o", "markersize": 3, "label": label}
            axes[0][column].plot(x, easy, **style)
            axes[1][column].plot(x, hard, **style)
        axes[0][column].set_title(f"Budget {budget:,} block-steps")
        axes[1][column].set_xlabel("Block-steps trained")
    axes[0][0].set_ylabel("Validation accuracy, cascade 0 (%)" if addition else "One-hop accuracy (%)")
    axes[1][0].set_ylabel("Validation accuracy, cascades >= 2 (%)" if addition else "Multi-hop accuracy (%)")
    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.set_ylim(-3, 103)
    axes[0][-1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
