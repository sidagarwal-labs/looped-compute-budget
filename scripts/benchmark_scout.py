"""Replay recorded tuning trajectories. --collect requires local logs; plotting uses only cells.csv."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from loopbudget.dashboard import parse_log  # noqa: E402
from loopbudget.scout import best_prefix, bounded_rate, prefix_scores, scale_endpoints  # noqa: E402
from loopbudget.train import TrainConfig, run_name, training_flops  # noqa: E402
from run_experiment_6 import plt  # noqa: E402
from run_experiment_10 import read_record, test_score, write_rows  # noqa: E402
from run_experiment_11 import loss_score, sha256  # noqa: E402
from run_experiment_12 import run_config  # noqa: E402


# Label, initial seeds, checkpoint (of 10). The existing one-rate screen uses 0.001.
POLICIES = {"fixed": ("One rate, 1 seed, 100%", 1, 10),
            "single": ("Grid, 1 seed, 20%", 1, 2),
            "quick": ("Grid, 2 seeds, 10%", 2, 1),
            "longer": ("Grid, 2 seeds, 20%", 2, 2),
            "half": ("Grid, 2 seeds, 50%", 2, 5)}
OUTPUT = ROOT / "results" / "performance" / "scouting"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def intervals(root: Path, experiment: int) -> dict[str, list]:
    log = root / "runs" / f"exp{experiment}-pipeline.log"
    runs = parse_log(log.read_text(encoding="utf-8"))["runs"]
    times = {}
    for run in runs:
        if not run["finished"]:
            continue
        if run["name"] in times or len(run["history"]) != 10 or not run["queued"]:
            raise ValueError(f"Ambiguous run timing in {log.name}: {run['name']}")
        times[run["name"]] = [(h["step"], (h["time"] - run["queued"]).total_seconds())
                              for h in run["history"]]
    return times


def replay_cell(cell: dict, design: dict, choice: dict, trials: dict, *, loss: bool) -> dict:
    grid = cell.get("grid", design.get("grid"))
    edge = {float(k): v for k, v in design.get("edge", cell.get("edge")).items()}
    seeds = design.get("selection_seeds", design.get("seeds"))
    if set(trials) != {(lr, s) for lr in choice["tried"] for s in seeds}:
        raise ValueError(f"Missing or duplicate selection trials: {cell['id']}")
    exemplar = next(iter(trials.values()))
    config = exemplar["config"]
    row = {"cell": cell["id"], "width": config.width, "parameters": exemplar["parameters"],
           "blocks": config.blocks, "loops": config.loops, "digits": config.digits,
           "train_pool_size": config.train_pool_size, "example_draws": config.steps * config.batch_size,
           "trials": len(trials), "full_seconds": sum(t["seconds"][-1] for t in trials.values()),
           "grid_seconds": sum(t["seconds"][-1] for (lr, _), t in trials.items() if lr in grid),
           "full_flops": sum(training_flops(t["config"]) for t in trials.values())}
    for policy, (_, seed_count, checkpoint) in POLICIES.items():
        rates = [0.001] if policy == "fixed" else grid
        keys = [(lr, s) for lr in rates for s in seeds[:seed_count]]
        scores = {k: prefix_scores(trials[k]["history"][checkpoint - 1], config.digits) for k in keys}
        candidate = best_prefix(scores, rates, seeds[:seed_count])
        row[f"{policy}_seconds"] = sum(trials[k]["seconds"][checkpoint - 1] for k in keys)
        row[f"{policy}_accuracy"] = candidate["validation_hard_pct"]
        if policy in ("quick", "longer"):
            row[f"{policy}_learned"] = candidate["learned"]
        if policy == "quick":
            row.update(quick_trials=len(keys),
                       quick_steps=exemplar["history"][0]["step"],
                       quick_flops=sum(training_flops(trials[k]["config"]) *
                                       trials[k]["history"][0]["step"] / trials[k]["config"].steps
                                       for k in keys))

    for order, sequence in (("forward", seeds), ("reverse", list(reversed(seeds)))):
        visited = set()

        def query(rate: float, seed: int) -> float:
            visited.add((rate, seed))
            return trials[rate, seed]["score"]

        rate, score = bounded_rate(grid, edge, sequence, query, loss=loss)
        if (rate != choice["lr"] or {lr for lr, _ in visited} != set(choice["tried"])
                or score != statistics.mean(trials[rate, s]["score"] for s in seeds)):
            raise ValueError(f"Rate or score changed for {cell['id']}")
        row[f"{order}_skipped"] = len(trials) - len(visited)
        row[f"{order}_saved"] = sum(t["seconds"][-1] for k, t in trials.items() if k not in visited)
    return row


def collect(root: Path, experiment: int) -> list[dict]:
    directory = root / "results" / f"experiment-{experiment}"
    frozen = load(directory / "plan.json")
    design, source = frozen["design"], frozen["source"]
    if design["smoke"] or source["git_dirty"] is not False:
        raise ValueError("Expected a registered research study")
    choices = {}
    for file in directory.glob("rates-*.json") if experiment >= 11 else [directory / "learning-rates.json"]:
        choices.update(load(file))
    timings = intervals(root, experiment)
    rows = []
    for cell in design["cells"]:
        name = cell["id"]
        choice = choices[name]
        trials = {}
        for relative, digest in choice["selection_sha256"].items():
            if sha256(root / relative) != digest:
                raise ValueError(f"Changed selection evidence: {relative}")
        for run in sorted({(root / p).parent for p in choice["selection_sha256"]}):
            config = TrainConfig(**load(run / "metrics.json")["config"])
            record = read_record(run, config, source)
            if experiment == 11:
                expected = {**design["base"], "loops": cell["loops"], "budget": cell["budget"]}
            else:
                expected = cell["config"]
            key = config.lr, config.init_seed
            if run_config({"config": expected}, *key) != config or key in trials or run.name != run_name(config):
                raise ValueError(f"Unexpected trial for {name}: {run}")
            history = record["history"]
            stamp = timings[run.name]
            if [s for s, _ in stamp] != [h["step"] for h in history] or stamp[0][1] <= 0:
                raise ValueError(f"Unmatched checkpoint time: {run}")
            if experiment >= 11:
                validation = loss_score(run, config, "validation", config.eval_per_bucket, design["validation_seed"])
                score = statistics.mean(validation[k] for k in range(config.digits))
            else:
                score = statistics.mean(100 * history[-1]["validation"][str(k)] for k in design["selection_cascades"])
            trials[key] = {"config": config, "history": history, "parameters": record["parameters"],
                           "seconds": [s for _, s in stamp], "score": score}
        row = replay_cell(cell, design, choice, trials, loss=experiment >= 11)
        row.update(experiment=experiment, stage=cell.get("stage", "grid"))
        # Experiment 11 reused its selection seeds. The new compute stage is reserved for a later check.
        if experiment != 11 and row["stage"] != "compute":
            confirmations, seconds = [], 0.0
            for seed in design["confirmation_seeds"]:
                config = run_config(cell, choice["lr"], seed)
                group = "exp9-pools" if experiment == 9 and config.train_pool_size else f"exp{experiment}"
                run = root / "runs" / group / run_name(config)
                read_record(run, config, source)
                accuracy = test_score(run, config, design)
                confirmations.append(statistics.mean(accuracy[k] for k in range(2, config.digits)))
                seconds += timings[run.name][-1][1]
            row.update(test_mean=statistics.mean(confirmations), confirm_seconds=seconds)
        else:
            row.update(test_mean=None, confirm_seconds=None)
        rows.append(row)
    return rows


def groups(rows: list[dict]) -> dict[str, list[dict]]:
    nine = [r for r in rows if r["experiment"] == 9]
    twelve = [r for r in rows if r["experiment"] == 12]
    return {
        "9: lower compute": [r for r in nine if "-C96000-p0" in r["cell"]],
        "9: higher compute": [r for r in nine if "-C192000-p0" in r["cell"]],
        "9: data": [r for r in nine if r["cell"].startswith("w256-l3-C192000-")],
        "10: width": [r for r in rows if r["experiment"] == 10],
        "12: capacity": [r for r in twelve if r["stage"] == "capacity"],
        "12: data": [r for r in twelve if r["cell"] == "baseline" or r["stage"] == "data"],
    }


def shortlist(group: list[dict], policy: str) -> dict:
    if len(group) < 2 or any(r["test_mean"] is None for r in group):
        raise ValueError("Each comparison needs at least two confirmed configurations")
    ordered = sorted(group, key=lambda r: (-r[f"{policy}_accuracy"], r["cell"]))
    top = ordered[:2]
    # Use test scores only to judge an already frozen validation ranking.
    best = max(r["test_mean"] for r in group)
    full = sum(r["full_seconds"] + r["confirm_seconds"] for r in group)
    screen = sum(r[f"{policy}_seconds"] for r in group)
    finalists = sum(r["full_seconds"] + r["confirm_seconds"] for r in top)
    return {"first_gap": best - top[0]["test_mean"], "gap": best - max(r["test_mean"] for r in top),
            "saving": 100 * (1 - (screen + finalists) / full), "top": [r["cell"] for r in top]}


def capacity_options(capacity: list[dict]) -> list[str]:
    """Explicitly price keeping the large endpoints instead of selecting only cheap finalists."""
    full = sum(r["full_seconds"] + r["confirm_seconds"] for r in capacity)
    quick = sum(r["quick_seconds"] for r in capacity)
    anchors = {"baseline", "width-512", "blocks-8"}
    matched = {"baseline", "width-256", "blocks-8"}
    options = [("All five, full tuning", capacity, 0, False),
               ("All five, exact rate bound", capacity, 0, True),
               ("Control + widest + deepest, exact rate bound",
                [r for r in capacity if r["cell"] in anchors], 0, True),
               ("Control + two 1.59M models, exact rate bound",
                [r for r in capacity if r["cell"] in matched], 0, True)]
    for policy, label in (("quick", "10%"), ("longer", "20%")):
        top = shortlist(capacity, policy)["top"]
        keep = [r for r in capacity if r["cell"] in top or r["cell"] == "baseline"]
        options.append((f"{label} screen + top two and control, full tuning", keep,
                        sum(r[f"{policy}_seconds"] for r in capacity), False))
    lines = ["## Keep the large endpoints when scale is the question", "",
             "The capacity study has five arms, all with 48,000 updates. "
             "Budgeted options below include the baseline and five fresh confirmations per retained arm. "
             "The exact bound uses forward seed order. Choosing endpoints up front needs no screen.", "",
             "| Strategy | Full arms | Job hours | Saved |",
             "| --- | --- | ---: | ---: |"]
    for label, keep, overhead, prune in options:
        cost = overhead + sum(r["full_seconds"] + r["confirm_seconds"] -
                              (r["forward_saved"] if prune else 0) for r in keep)
        lines.append(f"| {label} | {', '.join(r['cell'] for r in keep)} | {cost/3600:.2f} | "
                     f"{100*(1-cost/full):.1f}% |")
    lines += [f"| Diagnostic only: 10% screen | None | {quick/3600:.2f} | {100*(1-quick/full):.1f}% |",
              "", "Dropping the middle levels changes the question: it cannot establish curvature or "
              "an exponent. If the question is depth vs width at similar parameter counts, keep width-256 "
              "and blocks-8 instead of comparing differently sized endpoints.", ""]
    return lines


def read_cells(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return [{key: value if key in ("cell", "stage") else None if not value else float(value)
                 for key, value in row.items()} for row in csv.DictReader(file)]


def report(rows: list[dict], out: Path) -> None:
    comparisons = groups(rows)
    twelve = [r for r in rows if r["experiment"] == 12]
    endpoints = scale_endpoints(twelve)
    frontier = [r for r in twelve if r["cell"] in endpoints]
    quick_min = sum(r["quick_seconds"] for r in frontier) / 60
    longer_min = sum(r["longer_seconds"] for r in frontier) / 60
    full_min = sum(r["full_seconds"] for r in frontier) / 60
    hits = sum(r["quick_seconds"] <= r["full_seconds"] * 0.1 for r in rows)
    lines = ["# Cost of exploring larger models", "",
             "Retrospective replay, not a new training-speed record. A quick screen runs the first two "
             "seeds at every initial learning rate through the first scheduled validation (about 10% of updates). "
             "It keeps the original warmup and decay horizon. It does not tune to completion, try rate extensions, "
             "or give a test score.", "",
             "## A practical scale check", "",
             f"- {len(frontier)} separate cells: {', '.join(r['cell'] for r in frontier)}. "
             "These cover the control and largest observed width, stored depth, loop count, task length, "
             "training pool and draws. They do not combine every maximum in one model.",
             f"- **{quick_min:.1f} minutes** for that first look versus **{full_min:.1f} minutes** tuning "
             f"those same cells ({100*(1-quick_min/full_min):.1f}% less). A 20% screen instead costs "
             f"{longer_min:.1f} minutes. Independent prefix runs restart, not resume, if you request both.",
             "- Both screens still leave these extremes unresolved: "
             + ", ".join(r["cell"] for r in frontier if r["quick_learned"] < 2 and r["longer_learned"] < 2)
             + ". Give them a longer pilot or reserve them as explicit controls, not automatic rejects.",
             "- Screen broad grids. For two arms, go straight to a controlled comparison: a top-two "
             "screen discards nothing. For a scaling law, measure every required point, including failures.",
             "", "## Cost of the first look", "",
             "| Study | Cells | Full tuning (h) | Quick (h) | Time saved | vs initial grid only | FLOPs saved |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i in (9, 10, 11, 12, None):
        subset = [r for r in rows if i is None or r["experiment"] == i]
        full = sum(r["full_seconds"] for r in subset)
        grid = sum(r["grid_seconds"] for r in subset)
        quick = sum(r["quick_seconds"] for r in subset)
        ratio = sum(r["quick_flops"] for r in subset) / sum(r["full_flops"] for r in subset)
        lines.append(f"| {i or 'All'} | {len(subset)} | {full/3600:.2f} | {quick/3600:.2f} | "
                     f"{100*(1-quick/full):.2f}% | {100*(1-quick/grid):.2f}% | {100*(1-ratio):.2f}% |")
    lines += ["", f"Across {sum(r['trials'] for r in rows):g} original trials, {hits}/{len(rows)} cells "
              "individually met the 90% time reduction. Savings vary with the grid and setup costs.",
              "", "Time sums logged job-start to checkpoint intervals (seconds resolution), including setup "
              "and validation, excluding saving and later scoring. Overlapping jobs in Experiment 11 count "
              "separately. Full tuning includes the rates actually extended, not five-seed confirmation. "
              "FLOPs count training matmuls only. Neither measure is a forecast of elapsed time on new hardware.",
              "", "## How often did the screen miss?", "",
              "Rank each model by its highest mean hard validation accuracy across the initial rates "
              "(ties: lower rate, then cell ID). Only afterward compare to five fresh test seeds at the "
              "original fully tuned rates. A miss is the gap to the best observed test mean, in percentage "
              "points. These methods were examined post hoc. The six groups overlap; one has only two "
              "choices so its top-two check is trivial. Experiment 11 has no fresh seeds; "
              "lengths are different tasks. Neither is used to inflate this score.", "",
              "| Preview | All-study job h | Mean top-1 miss | Exact best in top 2 | Worst top-2 miss |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for policy, (label, _, _) in POLICIES.items():
        checks = [shortlist(g, policy) for g in comparisons.values()]
        hours = sum(r[f"{policy}_seconds"] for r in rows) / 3600
        lines.append(f"| {label} | {hours:.2f} | {statistics.mean(c['first_gap'] for c in checks):.2f} | "
                     f"{sum(c['gap'] == 0 for c in checks)}/{len(checks)} | {max(c['gap'] for c in checks):.2f} |")
    lines += ["", "These rankings use the raw signal even on cold starts, to expose the risk of "
              "automatic cuts. A winner in a two-model comparison is necessarily in the top two. "
              "Early accuracy is not an estimate of final accuracy.",
              "", "## What if only the two finalists get full research runs?", "",
              "Charge the screen plus a full restart, original tuning and all five confirmations for "
              "both shortlisted cells. This is a narrower question, not evidence on every model. "
              "A negative saving means the preview added work. Never drop required controls or call "
              "a slow starter a failure; retaining extra cells reduces savings.", "",
              "| Comparison | Cells | Two chosen at 10% | Miss (points) | Saved with 10% | Saved with 20% |",
              "| --- | ---: | --- | ---: | ---: | ---: |"]
    for name, group in comparisons.items():
        check = shortlist(group, "quick")
        lines.append(f"| {name} | {len(group)} | {', '.join(check['top'])} | {check['gap']:.2f} | "
                     f"{check['saving']:.1f}% | {shortlist(group, 'longer')['saving']:.1f}% |")
    lines += ["", "In the five-model capacity group, screening can appear very cheap precisely "
              "because it leaves out the large models. If the research question is about scaling, "
              "keep the large endpoint even if it ranks poorly at 10%.", ""]
    lines += capacity_options(comparisons["12: capacity"])
    lines += ["## Experiment 12: scale and cost", "",
              "Minutes for all initial two-seed prefixes vs the complete rate search per configuration. "
              "Learned = seeds at 90% easy validation accuracy at the preview rate. Fewer than 2 means "
              "unresolved. The compute-stage test outcomes are not used.", "",
              "| Cell | Parameters | Blocks x loops | Digits | Pool | Planned draws | 10% min | 20% min | Tuning min | Learned seeds at 10%, 20% |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in twelve:
        lines.append(f"| {r['cell']} | {r['parameters']:,.0f} | {r['blocks']:g} x {r['loops']:g} | "
                     f"{r['digits']:g} | {r['train_pool_size']:,.0f} | {r['example_draws']:,.0f} | "
                     f"{r['quick_seconds']/60:.1f} | {r['longer_seconds']/60:.1f} | "
                     f"{r['full_seconds']/60:.1f} | {r['quick_learned']:g}/2, {r['longer_learned']:g}/2 |")
    loops = sorted((r for r in twelve if r["cell"].startswith("high-loops-")),
                   key=lambda r: (-r["quick_accuracy"], r["cell"]))
    lines += ["", f"Exploratory prediction for the 768k loop grid: {loops[0]['loops']:g} and "
              f"{loops[1]['loops']:g} loops in the shortlist. Selection data were already visible; "
              "this is not preregistered evidence or a change to the campaign.",
              "", "## When every model must be tuned", "",
              "Run one complete seed at each initial rate, then finish the leading rate first. For later candidates, "
              "assume every remaining seed achieves zero loss (or 100% accuracy). Only skip seeds when "
              "even this cannot tie the leader. Reproduce the original selection objective, lower-rate "
              "tie break and extension. Forward and reversed seed orders are sensitivity checks, "
              "not permission to pick a lucky order.", "",
              "| Study | Rates reproduced | Trials skipped (forward / reverse) | Job h saved (forward / reverse) |",
              "| --- | ---: | ---: | ---: |"]
    for i in (9, 10, 11, 12):
        subset = [r for r in rows if r["experiment"] == i]
        saved = " / ".join(f"{sum(r[f'{order}_saved'] for r in subset)/3600:.2f}"
                           for order in ("forward", "reverse"))
        counts = " / ".join(f"{sum(r[f'{order}_skipped'] for r in subset):g}"
                            for order in ("forward", "reverse"))
        lines.append(f"| {i} | {len(subset)}/{len(subset)} | {counts} | {saved} |")
    lines += ["", "This preserves the selected rate and its validation score, not the missing losing-rate "
              "curves, full-grid analyses, divergence observations or the timing of a new execution. "
              "Do not use it where the entire grid is required. It is an alternative to early screening, "
              "not an extra percentage to add to it.", "", "![Cost and shortlist trade-off](tradeoff.png)", "",
              "Rebuild from [the aggregate inputs](cells.csv) with `python scripts/benchmark_scout.py`. "
              "Use `--collect` only with the original logs and frozen run evidence. "
              "[Screening commands and limitations](../../../README.md#fast-feedback-not-confirmation).", ""]
    (out / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    plot(twelve, comparisons, out / "tradeoff.png")


def plot(twelve: list[dict], comparisons: dict, path: Path) -> None:
    fig, (cost, outcome) = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.2, 1]})
    labels = [r["cell"] for r in twelve]
    cost.barh(labels, [r["full_seconds"]/60 for r in twelve], color="#c6d8ec", label="Full tuning")
    cost.barh(labels, [r["longer_seconds"]/60 for r in twelve], color="#edaf61", label="20% preview")
    cost.barh(labels, [r["quick_seconds"]/60 for r in twelve], color="#12615b", label="10% preview")
    cost.invert_yaxis()
    cost.legend()
    cost.set(title="Experiment 12: where the time goes", xlabel="Summed job minutes per configuration")
    for policy, offset, color in (("quick", -0.19, "#12615b"), ("longer", 0.19, "#edaf61")):
        savings = [shortlist(group, policy)["saving"] for group in comparisons.values()]
        positions = [i + offset for i in range(len(savings))]
        outcome.barh(positions, savings, height=0.36, color=color)
        for y, value in zip(positions, savings):
            outcome.text(max(0, value) + 2, y, f"{value:.0f}%", va="center")
    outcome.set_yticks(list(range(len(comparisons))), list(comparisons))
    outcome.invert_yaxis()
    outcome.axvline(0, color="#344152", lw=0.8)
    outcome.set(title="After retuning and confirming the top two", xlabel="Time saved (%) vs full group",
                xlim=(-15, 100))
    fig.suptitle("Retrospective: time to screen vs. time to confirm", fontsize=15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="rebuild aggregate inputs from local frozen evidence")
    args = parser.parse_args()
    csv_file = OUTPUT / "cells.csv"
    if args.collect:
        rows = [row for i in (9, 10, 11, 12) for row in collect(ROOT, i)]
        OUTPUT.mkdir(parents=True, exist_ok=True)
        write_rows(csv_file, rows)
    report(read_cells(csv_file), OUTPUT)
    print(f"Scouting cost and quality replay: {OUTPUT}")


if __name__ == "__main__":
    main()
