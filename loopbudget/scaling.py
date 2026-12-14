"""Descriptive cross-experiment table of final test-split runs (docs/scaling-analysis.md).

Nothing here pools incompatible runs. Every row keeps its experiment, task, format, rate,
seed, and compute so that plots can facet by them instead of averaging over them.
"""

import csv
import json
import math
from pathlib import Path
import re
import statistics

from loopbudget.analysis import T_975

# Final test-split runs only; rate-selection and onset runs are validation-only.
SOURCES = [(1, "exp1"), (2, "exp2"), (4, "exp4"), (6, "exp6"), (7, "exp7"), (8, "exp8"),
           (9, "exp9"), (9, "exp9-pools"), (10, "exp10"), (11, "exp11")]
# Experiment 11 test-scores every rate it tried; only each cell's frozen selected rate is final.
SELECTED_RATES = {"exp11": "experiment-11"}
EXPERIMENT_3 = ["test-carries.csv", "test-carries-c1.csv", "test-reversed.csv",
                "test-reversed-c1.csv"]
PRIMARY = {4: (2, 3), 8: (2, 3, 4, 5, 6, 7)}
LEARNED = 90.0  # final validation cascade-0 accuracy (%)
FIELDS = ["experiment", "run", "digits", "answer_format", "train_max_cascade", "schedule",
          "width", "heads", "blocks", "loops", "depth", "parameters", "steps", "block_steps",
          "example_draws", "flops", "lr", "seed", "pool", "cuda_graph", "learned",
          "test_per_bucket", "primary"] + [f"test_c{k}" for k in range(9)]


def primary_accuracy(digits: int, accuracy_by_cascade: dict[int, float]) -> float:
    """Unweighted mean over the hard, in-distribution cascades of the task, in percent."""
    return statistics.fmean(accuracy_by_cascade[c] for c in PRIMARY[digits])


def mean_interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and 95% t interval (descriptive; five seeds make it wide)."""
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, mean, mean
    half = T_975[min(len(values) - 1, max(T_975))] * statistics.stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def _row(experiment: int, run: str, config: dict, parameters: int, steps: int, flops: float,
         draws: int, per_bucket: int, buckets: dict[int, float], learned: bool | None) -> dict:
    row = {
        "experiment": experiment, "run": run, "digits": config["digits"],
        "answer_format": config.get("answer_format", "plain"),
        "train_max_cascade": config.get("train_max_cascade", 20),
        "schedule": "constant" if config.get("final_lr", 0.1) == 1 else "cosine",
        "width": config["width"], "heads": config["heads"], "blocks": config["blocks"], "loops": config["loops"],
        "depth": config["blocks"] * config["loops"], "parameters": parameters, "steps": steps,
        "block_steps": steps * config["blocks"] * config["loops"], "example_draws": draws,
        "flops": flops, "lr": config["lr"], "seed": config["init_seed"],
        "pool": config.get("train_pool_size", 0), "cuda_graph": config.get("cuda_graph", False),
        "learned": learned, "test_per_bucket": per_bucket,
        "primary": primary_accuracy(config["digits"], buckets)}
    for cascade in range(9):
        row[f"test_c{cascade}"] = buckets.get(cascade, "")
    return row


def selected_rates(root: Path, results: str) -> dict[str, float]:
    """Frozen rate per cell ("l{loops}-B{block_steps}") from every rates-B*.json of a study."""
    rates = {}
    for path in sorted((root / "results" / results).glob("rates-B*.json")):
        rates.update({cell: record["lr"]
                      for cell, record in json.loads(path.read_text(encoding="utf-8")).items()})
    return rates


def collect_runs(root: Path) -> list[dict]:
    """One row per finished run, scored at its trained loop count on the test split."""
    rows = []
    for experiment, directory in SOURCES:
        if not (root / "runs" / directory).is_dir():
            continue
        frozen = selected_rates(root, SELECTED_RATES[directory]) if directory in SELECTED_RATES else None
        for run in sorted((root / "runs" / directory).iterdir()):
            report = run / "eval-test.json"
            if not report.exists():
                continue
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            config = metrics["config"]
            if frozen is not None:
                cell = f"l{config['loops']}-B{metrics['steps'] * config['blocks'] * config['loops']}"
                if frozen.get(cell) != config["lr"]:
                    continue
            evaluation = json.loads(report.read_text(encoding="utf-8"))
            buckets = {int(c): 100 * s["accuracy"]
                       for c, s in evaluation["results"][str(config["loops"])]["buckets"].items()}
            validation = metrics["validation"]["buckets"]["0"]["accuracy"] * 100
            draws = metrics.get("sampled_examples", metrics["history"][-1]["step"] * config["batch_size"])
            rows.append(_row(experiment, run.name, config, metrics["parameters"], metrics["steps"],
                             metrics["approx_training_flops"], draws, evaluation["per_bucket"],
                             buckets, validation >= LEARNED))
    return rows


def collect_experiment_3(root: Path, runs: list[dict]) -> list[dict]:
    """Experiment 3's formats only exist as committed CSVs; reuse a plain run for its config."""
    template = next(r for r in runs if r["experiment"] == 1 and r["blocks"] == 2 and r["loops"] == 1)
    rows = []
    for name in EXPERIMENT_3:
        by_run: dict[str, list[dict]] = {}
        for record in csv.DictReader((root / "results" / "experiment-3" / name).open(encoding="utf-8")):
            by_run.setdefault(record["run"], []).append(record)
        for run, records in sorted(by_run.items()):
            first = records[0]
            answer_format = "carries" if run.endswith("carries") else "reversed"
            config = {"digits": 4, "answer_format": answer_format, "width": template["width"],
                      "heads": template["heads"], "blocks": int(first["blocks"]),
                      "loops": int(first["loops"]), "lr": float(first["lr"]),
                      "init_seed": int(first["init_seed"]),
                      "train_max_cascade": 1 if re.search(r"-c1-", run) else 20}
            buckets = {int(r["cascade"]): 100 * float(r["accuracy"]) for r in records}
            rows.append(_row(3, run, config, int(first["parameters"]), int(first["steps"]),
                             float(first["approx_training_flops"]), int(first["steps"]) * 64,
                             int(first["n"]), buckets, None))
    return rows


def write_runs(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "learned": "" if row["learned"] is None else int(row["learned"])})


def read_runs(path: Path) -> list[dict]:
    integers = {"experiment", "digits", "train_max_cascade", "width", "heads", "blocks", "loops",
                "depth", "parameters", "steps", "block_steps", "example_draws", "seed", "pool",
                "test_per_bucket"}
    floats = {"flops", "lr", "primary"} | {f"test_c{k}" for k in range(9)}
    rows = []
    with path.open(encoding="utf-8") as file:
        records = list(csv.DictReader(file))
    for record in records:
        row = dict(record)
        for key in integers:
            row[key] = int(record[key])
        for key in floats:
            row[key] = float(record[key]) if record[key] != "" else None
        row["cuda_graph"] = record["cuda_graph"] == "True"
        row["learned"] = None if record["learned"] == "" else bool(int(record["learned"]))
        rows.append(row)
    return rows


# A cell is every seed of one identical training configuration; configurations that differ in
# schedule, rate, task, format, or numerics are never merged.
CELL = ("digits", "answer_format", "train_max_cascade", "schedule", "width", "heads", "blocks",
        "loops", "steps", "lr", "pool", "cuda_graph")
CELL_FIELDS = list(CELL) + ["experiments", "seeds", "learned_seeds", "parameters", "depth",
                            "block_steps", "example_draws", "flops", "mean", "sd", "min", "max"]


def cells(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in CELL), []).append(row)
    summary = []
    for key, members in sorted(groups.items(), key=lambda item: (item[1][0]["digits"],
                                                                 item[1][0]["flops"], item[0])):
        values = [m["primary"] for m in members]
        known = [m["learned"] for m in members if m["learned"] is not None]
        first = members[0]
        summary.append({
            **dict(zip(CELL, key)),
            "experiments": "+".join(str(e) for e in sorted({m["experiment"] for m in members})),
            "seeds": len(members), "learned_seeds": sum(known) if known else "",
            "parameters": first["parameters"], "depth": first["depth"],
            "block_steps": first["block_steps"], "example_draws": first["example_draws"],
            "flops": first["flops"], "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values), "max": max(values)})
    return summary


def write_cells(summary: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CELL_FIELDS)
        writer.writeheader()
        writer.writerows(summary)


def all_learned(members: list[dict]) -> bool:
    """True unless some seed with a recorded validation score missed cascade-0 >= 90%."""
    return all(m["learned"] for m in members if m["learned"] is not None)


def _mean_text(members: list[dict]) -> str:
    star = "" if all_learned(members) else "*"
    return f"{statistics.fmean(m['primary'] for m in members):.1f}{star} ({len(members)})"


def _four_digit_plain(rows: list[dict], schedule: str) -> list[dict]:
    return [r for r in rows if r["digits"] == 4 and r["answer_format"] == "plain"
            and r["train_max_cascade"] == 20 and r["schedule"] == schedule]


EXPERIMENTS = {
    1: "4-digit; loops x blocks at 12k-48k block-steps; per-arm rates", 2: "4-digit; trained on cascades 0-1 only",
    3: "4-digit; written carries and reversed answers", 4: "4-digit; equal 6,000 updates; constant rate",
    6: "4-digit; 96k block-steps", 7: "4-digit; rate-tuned 2x3 vs 2x1 at 24k and 48k",
    8: "4-digit; tuned 3 vs 1 loops at 96k", 9: "8-digit; width x loops at matched FLOPs, data pools",
    10: "8-digit; width 128 vs 256 at equal 48,000 updates"}
UPDATE_BINS = ((0, 4000, "<4k"), (4000, 8000, "4k to <8k"), (8000, 16000, "8k to <16k"),
               (16000, 32000, "16k to <32k"), (32000, 10**9, ">=32k"))


def _grid(header: list[str], body: list[list[str]]) -> list[str]:
    return (["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
            + ["| " + " | ".join(row) + " |" for row in body])


def analysis_report(rows: list[dict]) -> str:
    """Markdown tables behind the figures; every number is computed from the run table."""
    lines = ["# Cross-experiment synthesis (descriptive)", "",
             "One row per finished run, scored on the test split at its trained loop count. "
             "Primary accuracy is the unweighted mean over cascades 2-3 (4-digit) or 2-7 (8-digit). "
             "Cells are identical configurations; mean (seeds), `*` = not every seed reached "
             "validation cascade-0 >= 90%. Nothing is pooled across tasks, schedules, rates, or "
             "numerics, and no curve is fitted.", "", "## Coverage", ""]
    body = []
    for experiment, description in EXPERIMENTS.items():
        members = [r for r in rows if r["experiment"] == experiment]
        body.append([str(experiment), description, str(len(members)),
                     str(len({tuple(r[k] for k in CELL) for r in members}))])
    lines += _grid(["Experiment", "Design", "Runs", "Cells"], body)

    lines += ["", "## 4-digit loops at matched block-steps (cosine schedule)", "",
              "Block-steps = updates x stored blocks x loops, so more loops means fewer updates.", ""]
    four = _four_digit_plain(rows, "cosine")
    body = []
    for budget in sorted({r["block_steps"] for r in four}):
        for blocks, lr in sorted({(r["blocks"], r["lr"]) for r in four if r["block_steps"] == budget}):
            row = [f"{budget:,}", f"{blocks} blocks", f"{lr:g}"]
            for loops in (1, 2, 3, 4, 6):
                members = [r for r in four if (r["block_steps"], r["blocks"], r["lr"], r["loops"])
                           == (budget, blocks, lr, loops)]
                row.append(_mean_text(members) if members else "-")
            body.append(row)
    lines += _grid(["Block-steps", "Stored", "Rate", "1 loop", "2 loops", "3 loops", "4 loops",
                    "6 loops"], body)

    lines += ["", "## 4-digit loops at equal updates (Experiment 4: 6,000 updates, constant rate)", ""]
    constant = _four_digit_plain(rows, "constant")
    body = []
    for blocks, lr in sorted({(r["blocks"], r["lr"]) for r in constant}):
        row = [f"{blocks} blocks", f"{lr:g}"]
        for loops in (1, 2, 3, 4, 6):
            members = [r for r in constant if (r["blocks"], r["lr"], r["loops"]) == (blocks, lr, loops)]
            row.append(_mean_text(members) if members else "-")
        body.append(row)
    lines += _grid(["Stored", "Rate", "1 loop", "2 loops", "3 loops", "4 loops", "6 loops"], body)

    lines += ["", "## 8-digit cells (online data, cosine schedule)", ""]
    body = []
    eight = [r for r in rows if r["digits"] == 8 and r["pool"] == 0]
    for key, members in sorted(_group(eight, lambda r: (r["width"], r["loops"], r["steps"], r["lr"])).items(),
                               key=lambda item: (item[1][0]["flops"], item[0])):
        first = members[0]
        sd = statistics.stdev(m["primary"] for m in members)
        learned = sum(m["learned"] for m in members)
        body.append([str(first["width"]), str(first["loops"]), f"{first['steps']:,}",
                     f"{first['flops']:.3g}", f"{first['lr']:g}", f"{learned}/{len(members)}",
                     f"{statistics.fmean(m['primary'] for m in members):.1f} (sd {sd:.1f})",
                     "+".join(str(e) for e in sorted({m['experiment'] for m in members}))])
    lines += _grid(["Width", "Loops", "Updates", "FLOPs", "Rate", "Learned", "Primary %",
                    "Experiment"], body)

    lines += ["", "## Learning against optimizer updates", "",
              "Runs whose final validation cascade-0 accuracy reached 90%, by number of updates "
              "(cosine schedule; observational, rates and loops are mixed).", ""]
    body = []
    for label, selected in (("4-digit, 1 loop", [r for r in four if r["loops"] == 1]),
                            ("4-digit, 2+ loops", [r for r in four if r["loops"] > 1]),
                            ("8-digit, 1 loop", [r for r in eight if r["loops"] == 1]),
                            ("8-digit, 2+ loops", [r for r in eight if r["loops"] > 1])):
        row = [label]
        for low, high, _ in UPDATE_BINS:
            members = [r for r in selected if low <= r["steps"] < high]
            row.append(f"{sum(m['learned'] for m in members)}/{len(members)}" if members else "-")
        body.append(row)
    lines += _grid(["Runs"] + [name for *_, name in UPDATE_BINS], body)

    lines += ["", "## Weight sharing at depth 6 (4-digit, rate 0.001, equal FLOPs and updates)", ""]
    body = []
    for budget in sorted({r["block_steps"] for r in four}):
        shared = [r for r in four if (r["block_steps"], r["blocks"], r["loops"], r["lr"]) == (budget, 2, 3, 0.001)]
        untied = [r for r in four if (r["block_steps"], r["blocks"], r["loops"], r["lr"]) == (budget, 6, 1, 0.001)]
        if shared and untied:
            gap = (statistics.fmean(r["primary"] for r in untied)
                   - statistics.fmean(r["primary"] for r in shared))
            body.append([f"{budget:,}", _mean_text(shared), _mean_text(untied), f"{gap:+.1f}"])
    lines += _grid(["Block-steps", "2 blocks x 3 loops", "6 blocks x 1 loop", "Untied minus shared"], body)

    lines += ["", "## Answer format (4-digit, 2 blocks x 1 loop)", ""]
    body = []
    for label, tmc in (("trained on all cascades, cascades 2-3", 20), ("trained on cascades 0-1, unseen 2-3", 1)):
        for fmt in ("plain", "carries", "reversed"):
            members = [r for r in rows if r["digits"] == 4 and r["answer_format"] == fmt
                       and r["train_max_cascade"] == tmc and r["schedule"] == "cosine"
                       and r["blocks"] == 2 and r["loops"] == 1]
            for key, cell in sorted(_group(members, lambda r: (r["flops"] // 1e12, r["lr"])).items()):
                body.append([label, fmt, f"{cell[0]['flops']:.3g}", f"{cell[0]['lr']:g}", _mean_text(cell)])
    lines += _grid(["Training", "Format", "FLOPs", "Rate", "Primary %"], body)

    lines += ["", "## Limits", "",
              "- Seeds, rate-selection protocols, task length, and (Experiment 4) schedule differ "
              "between experiments; cells from different experiments are comparable only where the "
              "configuration is identical.",
              "- Several cells sit on the edge of their rate grid or have unlearned seeds, so "
              "differences between cells can be optimization effects rather than capacity effects.",
              "- Two widths, at most five loop counts, and one task per digit count cannot identify "
              "a scaling exponent; none is fitted or claimed.", ""]
    return "\n".join(lines)


def _group(rows: list[dict], key) -> dict:
    groups: dict = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return groups
