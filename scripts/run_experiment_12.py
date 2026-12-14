"""Staged scaling of width, stored depth, task length, data and recurrent compute.

See docs/protocol-12.md. Research runs require a clean pinned CUDA worktree.
--root selects the output checkout; --smoke uses disposable small settings.
"""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget.data import EVAL_SEED, VOCAB  # noqa: E402
from loopbudget.model import LoopedTransformer  # noqa: E402
from loopbudget.train import (TrainConfig, environment, evaluate_losses, evaluate_run,  # noqa: E402
                              resolve_device, run_name, sweep, training_flops)
from run_experiment_1 import keep_awake  # noqa: E402
from run_experiment_6 import interval, plt  # noqa: E402
from run_experiment_10 import (freeze, read_record, study_lock, test_score,  # noqa: E402
                               validation_score, verify_source, write_rows)
from run_experiment_11 import loss_score, pick_rate, sha256  # noqa: E402


def study_plan(smoke: bool = False, smoke_cuda: bool = False) -> dict:
    base = (TrainConfig(digits=3, width=16, heads=2, loops=2, budget=96,
                        batch_size=4, evaluations=2, eval_per_bucket=3,
                        cuda_graph=smoke_cuda) if smoke else
            TrainConfig(digits=8, width=128, heads=4, loops=2, budget=192_000,
                        cuda_graph=True))
    widths = (32, 64) if smoke else (256, 512)
    digits = (4, 5) if smoke else (12, 16)
    pools = (8, 32) if smoke else (262_144, 1_048_576)
    high_budget = base.budget * 4
    loop_counts = (1, 2, 4) if smoke else (1, 2, 3, 4, 6, 8, 16)
    cells = []

    def add(name: str, stage: str, config: TrainConfig) -> None:
        grid = ([1e-3, 3e-3] if smoke else
                [3e-4, 1e-3, 3e-3] if config.width > base.width or config.blocks > 2
                else [1e-3, 3e-3, 6e-3])
        model = LoopedTransformer(config.width, config.heads, config.blocks, config.loops)
        cells.append({"id": name, "stage": stage, "config": asdict(config), "grid": grid,
                      "edge": {str(grid[0]): grid[0] / 2, str(grid[-1]): grid[-1] * 2},
                      "parameters": sum(p.numel() for p in model.parameters())})

    add("baseline", "capacity", base)
    for width in widths:
        add(f"width-{width}", "capacity", replace(base, width=width))
    for blocks in (4, 8):
        add(f"blocks-{blocks}", "capacity",
            replace(base, blocks=blocks, budget=base.steps * blocks * base.loops))
    for count in digits:
        add(f"digits-{count}", "length", replace(base, digits=count))
    for size in pools:
        add(f"pool-{size}", "data", replace(base, train_pool_size=size))
    add("budget-bridge", "compute", replace(base, budget=base.budget * 2))
    for loops in loop_counts:
        add(f"high-loops-{loops}", "compute", replace(base, loops=loops, budget=high_budget))
    return {
        "version": 1, "smoke": smoke, "stages": ["capacity", "length", "data", "compute"],
        "selection_seeds": [601] if smoke else [601, 602],
        "confirmation_seeds": [701, 702] if smoke else [701, 702, 703, 704, 705],
        "validation_seed": EVAL_SEED, "test_seed": 20261214,
        "test_per_bucket": 4 if smoke else 400, "learning_c0_pct": 90,
        "chance_loss": math.log(len(VOCAB)),
        "common_cascades": list(range(2, base.digits)),
        "comparisons": [
            [f"width-{widths[-1]}", "baseline"],
            ["blocks-8", "baseline"],
            [f"pool-{pools[-1]}", f"pool-{pools[0]}"],
            ["high-loops-2", "baseline"],
            ["high-loops-4", "high-loops-2"],
        ],
        "cells": cells,
    }


def cell_fields(cell: dict) -> dict:
    config = TrainConfig(**cell["config"])
    return {"cell": cell["id"], "stage": cell["stage"], "width": config.width,
            "parameters": cell["parameters"], "blocks": config.blocks, "loops": config.loops,
            "digits": config.digits, "train_pool_size": config.train_pool_size,
            "optimizer_steps": config.steps, "block_steps": config.budget,
            "example_draws": config.steps * config.batch_size,
            "estimated_training_flops": training_flops(config)}


def run_config(cell: dict, rate: float, seed: int) -> TrainConfig:
    return replace(TrainConfig(**cell["config"]), lr=rate, init_seed=seed, data_seed=seed)


def run_directory(root: Path, plan: dict, config: TrainConfig, selection: bool = False) -> Path:
    name = "exp12-smoke" if plan["smoke"] else "exp12"
    return root / "runs" / (name + ("-select" if selection else "")) / run_name(config)


def ensure_run(root: Path, plan: dict, config: TrainConfig, source: dict,
               device: torch.device, log: Callable[[str], None], selection: bool = False) -> dict:
    verify_source(source, device)
    run = run_directory(root, plan, config, selection)
    if not any((run / name).exists() for name in ("metrics.json", "failed.json")):
        sweep(config, run.parent, [config.blocks], [config.loops], [config.budget], [config.lr],
              [config.init_seed], device, log, workers=1)
    verify_source(source, device)
    return read_record(run, config, source)


def select_stage(root: Path, results: Path, plan: dict, stage: str, source: dict,
                 device: torch.device, log: Callable[[str], None]) -> dict:
    choices, rows = {}, []
    for cell in (c for c in plan["cells"] if c["stage"] == stage):
        scores: dict[float, list[float]] = {}
        evidence = {}

        def candidate(rate: float) -> None:
            scores[rate] = []
            for seed in plan["selection_seeds"]:
                config = run_config(cell, rate, seed)
                record = ensure_run(root, plan, config, source, device, log, selection=True)
                run = run_directory(root, plan, config, selection=True)
                path = record["record_path"]
                evidence[path.relative_to(root).as_posix()] = sha256(path)
                score = plan["chance_loss"]
                if not record["failed"]:
                    path = run / "eval-validation-loss.json"
                    if not path.exists():
                        evaluate_losses(run, "validation", device, config.eval_per_bucket,
                                        plan["validation_seed"])
                    losses = loss_score(run, config, "validation", config.eval_per_bucket,
                                        plan["validation_seed"])
                    score = statistics.mean(losses[c] for c in range(config.digits))
                    evidence[path.relative_to(root).as_posix()] = sha256(path)
                scores[rate].append(score)
                rows.append({**cell_fields(cell), "seed": seed, "lr": rate,
                             "status": "diverged" if record["failed"] else "done",
                             "validation_selection_loss": score})

        log(f"Selecting {cell['id']}")
        for rate in cell["grid"]:
            candidate(rate)
        initial = pick_rate(scores)
        edge = {float(key): value for key, value in cell["edge"].items()}
        if initial in edge:
            log(f"Grid edge: {cell['id']} adding {edge[initial]:g} once")
            candidate(edge[initial])
        selected = pick_rate(scores)
        choices[cell["id"]] = {
            "lr": selected, "tried": sorted(scores),
            "boundary": selected in (min(scores), max(scores)),
            "selection_loss": {str(rate): statistics.mean(values)
                               for rate, values in sorted(scores.items())},
            "selection_sha256": evidence,
        }
        log(f"Selected {cell['id']}: lr={selected:g}")
    freeze(results / f"rates-{stage}.json", choices)
    write_rows(results / f"selection-{stage}.csv", rows)
    return choices


def confirm_stage(root: Path, plan: dict, stage: str, choices: dict, source: dict,
                  device: torch.device, log: Callable[[str], None]) -> dict:
    cells = [c for c in plan["cells"] if c["stage"] == stage]
    for seed in plan["confirmation_seeds"]:
        for cell in cells:
            config = run_config(cell, choices[cell["id"]]["lr"], seed)
            ensure_run(root, plan, config, source, device, log)
    evidence = {}
    for cell in cells:
        for seed in plan["confirmation_seeds"]:
            verify_source(source, device)
            config = run_config(cell, choices[cell["id"]]["lr"], seed)
            run = run_directory(root, plan, config)
            record = read_record(run, config, source)
            paths = [record["record_path"]]
            if not record["failed"]:
                if not (run / "eval-test.json").exists():
                    evaluate_run(run, "test", device, plan["test_per_bucket"],
                                 eval_seed=plan["test_seed"])
                if not (run / "eval-test-loss.json").exists():
                    evaluate_losses(run, "test", device, plan["test_per_bucket"],
                                    plan["test_seed"])
                test_score(run, config, plan)
                loss_score(run, config, "test", plan["test_per_bucket"], plan["test_seed"])
                paths += [run / "eval-test.json", run / "eval-test-loss.json"]
            for path in paths:
                evidence[path.relative_to(root).as_posix()] = sha256(path)
            log(f"Scored test: {cell['id']} seed {seed}")
    return evidence


def collect(root: Path, results: Path, plan: dict, source: dict) -> list[dict]:
    rows = []
    max_digits = max(c["config"]["digits"] for c in plan["cells"])
    for stage in plan["stages"]:
        finished = results / f"complete-{stage}.json"
        if not finished.exists():
            break
        evidence = json.loads(finished.read_text(encoding="utf-8"))
        for path, digest in evidence.items():
            if sha256(root / path) != digest:
                raise ValueError(f"Changed confirmation evidence: {path}")
        choices = json.loads((results / f"rates-{stage}.json").read_text(encoding="utf-8"))
        for cell in (c for c in plan["cells"] if c["stage"] == stage):
            choice = choices[cell["id"]]
            for path, digest in choice["selection_sha256"].items():
                if sha256(root / path) != digest:
                    raise ValueError(f"Changed rate-selection evidence: {path}")
            for seed in plan["confirmation_seeds"]:
                config = run_config(cell, choice["lr"], seed)
                run = run_directory(root, plan, config)
                record = read_record(run, config, source)
                validation = validation_score(record, config)
                accuracy = (validation if record["failed"] else test_score(run, config, plan))
                losses = ({k: plan["chance_loss"] for k in range(config.digits + 1)}
                          if record["failed"] else loss_score(
                              run, config, "test", plan["test_per_bucket"], plan["test_seed"]))
                rows.append({
                    **cell_fields(cell), "seed": seed, "lr": config.lr,
                    "boundary": choice["boundary"], "test_seed": plan["test_seed"],
                    "status": "diverged" if record["failed"] else "done",
                    "validation_c0": validation[0],
                    "learned": validation[0] >= plan["learning_c0_pct"],
                    "hard_accuracy": statistics.mean(accuracy[k] for k in range(2, config.digits)),
                    "hard_loss": statistics.mean(losses[k] for k in range(2, config.digits)),
                    "common_accuracy": statistics.mean(accuracy[k] for k in plan["common_cascades"]),
                    "train_seconds": record.get("train_seconds"),
                    "pool_unique_seen": record.get("data_pool_unique_seen"),
                    "pool_setup_seconds": record.get("data_setup_seconds"),
                    **{f"test_c{k}": accuracy.get(k) for k in range(max_digits + 1)},
                    **{f"loss_c{k}": losses.get(k) for k in range(max_digits + 1)},
                })
    return rows


def write_results(root: Path, results: Path, plan: dict, source: dict) -> None:
    rows = collect(root, results, plan, source)
    if not rows:
        raise ValueError("No fully scored stage is available")
    write_rows(results / "test.csv", rows)
    groups = {c["id"]: [r for r in rows if r["cell"] == c["id"]] for c in plan["cells"]}
    groups = {name: members for name, members in groups.items() if members}
    complete = len(groups) == len(plan["cells"])
    prefix = "SMOKE ONLY - " if plan["smoke"] else "" if complete else "INTERIM - "
    lines = [f"# {prefix}Experiment 12: staged multidimensional scaling", "",
             f"Source: `{source['git_commit']}`. Test seed {plan['test_seed']}; "
             f"confirmation seeds {plan['confirmation_seeds']}. "
             f"{len(groups)}/{len(plan['cells'])} cells scored.", "",
             "Rates are selected on separate training seeds using validation loss. "
             "Hard metrics average cascades 2 through digits-1; common accuracy uses "
             f"cascades {plan['common_cascades']}. Lengths are distinct tasks, not one scaling curve.",
             "", "| Cell | Parameters | Digits | Blocks x loops | Updates | FLOPs | "
             "Hard loss | Hard accuracy % | Common accuracy % | Learned | Rate | Edge |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    for name, members in groups.items():
        row = members[0]
        lines.append(
            f"| {name} | {row['parameters']:,} | {row['digits']} | {row['blocks']} x {row['loops']} | "
            f"{row['optimizer_steps']:,} | {row['estimated_training_flops']:.3g} | "
            f"{statistics.mean(r['hard_loss'] for r in members):.4f} | "
            f"{statistics.mean(r['hard_accuracy'] for r in members):.2f} | "
            f"{statistics.mean(r['common_accuracy'] for r in members):.2f} | "
            f"{sum(r['learned'] for r in members)}/{len(members)} | {row['lr']:g} | {row['boundary']} |")
    lines += ["", "## Pre-specified descriptive contrasts", "",
              "Candidate minus baseline; 95% paired-seed t intervals are unadjusted, "
              "not significance decisions. No exponent or universal law is fitted.", ""]
    for candidate, baseline in plan["comparisons"]:
        if candidate not in groups or baseline not in groups:
            continue
        left = {r["seed"]: r for r in groups[candidate]}
        right = {r["seed"]: r for r in groups[baseline]}
        gaps = [left[s]["hard_accuracy"] - right[s]["hard_accuracy"] for s in sorted(left)]
        low, high = interval(gaps)
        learned = min(sum(r["learned"] for r in arm) for arm in (groups[candidate], groups[baseline]))
        limited = learned < min(4, len(plan["confirmation_seeds"]))
        lines.append(f"- {candidate} minus {baseline}: {statistics.mean(gaps):+.2f} points "
                     f"[{low:+.2f}, {high:+.2f}], {sum(g > 0 for g in gaps)}/{len(gaps)} positive; "
                     f"learning-limited: {limited}.")
    loop_cells = [name for name in groups if name.startswith("high-loops-")]
    if loop_cells:
        best_loss = min(loop_cells, key=lambda n: (
            statistics.mean(r["hard_loss"] for r in groups[n]), groups[n][0]["loops"]))
        best_accuracy = min(loop_cells, key=lambda n: (
            -statistics.mean(r["hard_accuracy"] for r in groups[n]), groups[n][0]["loops"]))
        lines += ["", "## Largest-budget measured optimum", "",
                  f"- Lowest mean hard loss: {groups[best_loss][0]['loops']} loops.",
                  f"- Highest mean hard accuracy: {groups[best_accuracy][0]['loops']} loops.",
                  "- These are measured grid winners, not interpolated optima or a fitted exponent."]
    lines += ["", "## Limits", "",
              "- Capacity, length and pool cells match updates and example draws, not FLOPs.",
              "- The high-budget loop sweep matches block-steps; its estimated FLOPs differ slightly.",
              "- More data draws are not measured unique online examples. Fixed pools record entries visited.",
              "- Shared baselines are reused, not independent replications. Historical seeds are not pooled.",
              "- The grid changes one dimension at a time; it does not test all combinations or interactions.",
              "- Loss and accuracy need not rank cells identically. Floor/ceiling cells and learning failures remain visible.",
              "", "![Scaling panels](scaling.png)", ""]
    (results / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    plot_results(groups, results)


def plot_results(groups: dict[str, list[dict]], results: Path) -> None:
    panels = [
        ("Width: equal updates", ["baseline"] + [n for n in groups if n.startswith("width-")], "width"),
        ("Stored depth: equal updates", ["baseline"] + [n for n in groups if n.startswith("blocks-")], "blocks"),
        ("Task length: common cascades", ["baseline"] + [n for n in groups if n.startswith("digits-")], "digits"),
        ("Data diversity: equal updates", [n for n in groups if n.startswith("pool-")], "train_pool_size"),
        ("Training exposure: 2 loops", [n for n in ("baseline", "budget-bridge", "high-loops-2") if n in groups], "optimizer_steps"),
        ("Loops: largest matched budget", [n for n in groups if n.startswith("high-loops-")], "loops"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(15, 8))
    for axis, (title, names, key) in zip(axes.flat, panels):
        names = [name for name in names if name in groups]
        metric = "common_accuracy" if key == "digits" else "hard_accuracy"
        for name in names:
            members = groups[name]
            x = members[0][key]
            axis.scatter([x] * len(members), [r[metric] for r in members], alpha=0.35)
        if names:
            names.sort(key=lambda name: groups[name][0][key])
            axis.plot([groups[n][0][key] for n in names],
                      [statistics.mean(r[metric] for r in groups[n]) for n in names],
                      color="black", marker="D", label="seed mean")
        else:
            axis.text(0.5, 0.5, "Not scored yet", ha="center", transform=axis.transAxes)
        axis.set(title=title, xlabel=key, ylabel="test exact match (%)", ylim=(-3, 103))
        axis.grid(alpha=0.25)
    figure.suptitle("Experiment 12: separate scaling axes (dots = fresh training seeds)")
    figure.tight_layout()
    figure.savefig(results / "scaling.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = study_plan(args.smoke, args.smoke and args.device == "cuda")
    if args.plan:
        print(json.dumps({**plan, "computed_cells": [cell_fields(c) for c in plan["cells"]]}, indent=2))
        return
    device = resolve_device(args.device)
    source = environment(device)
    if not args.smoke and (device.type != "cuda" or source["git_dirty"] is not False
                           or source["git_commit"] is None):
        raise ValueError("Research runs require CUDA and a clean, pinned Git worktree")
    root = args.root.resolve()
    name = "exp12-smoke" if args.smoke else "exp12"
    results = root / "results" / ("experiment-12-smoke" if args.smoke else "experiment-12")
    results.mkdir(parents=True, exist_ok=True)
    log_path = root / "runs" / f"{name}-pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    with study_lock(root / "runs" / f"{name}.lock"):
        freeze(results / "plan.json", {"design": plan, "source": source})
        write_rows(results / "plan.csv", [cell_fields(c) for c in plan["cells"]])
        if args.write:
            write_results(root, results, plan, source)
            return
        keep_awake()
        for stage in plan["stages"]:
            log(f"Stage {stage}: Experiment 12 validation-only rate selection")
            choices = select_stage(root, results, plan, stage, source, device, log)
            log(f"Stage {stage}: frozen rates; fresh-seed confirmation")
            evidence = confirm_stage(root, plan, stage, choices, source, device, log)
            verify_source(source, device)
            freeze(results / f"complete-{stage}.json", evidence)
            write_results(root, results, plan, source)
            log(f"Stage {stage}: report written")
        log(f"Done: {results.relative_to(root).as_posix()}/analysis.md")


if __name__ == "__main__":
    main()
