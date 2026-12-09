"""Compute-matched width/loop scaling and a separate data-diversity ablation.

See docs/protocol-9.md. Run from a clean, pinned worktree; --root selects where
outputs go. --plan prints the design without training; --smoke uses disposable
small settings and separate output names. --write only rebuilds completed reports.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Callable, Iterator

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget.analysis import AGREEING_SEEDS, THRESHOLD  # noqa: E402
from loopbudget.data import EVAL_SEED, evaluation_set  # noqa: E402
from loopbudget.model import LoopedTransformer  # noqa: E402
from loopbudget.train import (TrainConfig, environment, evaluate_run, resolve_device,  # noqa: E402
                              run_name, sweep, training_flops, write_json)
from run_experiment_1 import keep_awake  # noqa: E402
from run_experiment_6 import gap_lines, interval, plt  # noqa: E402

GRID = (3e-4, 1e-3, 3e-3)
EDGE = {3e-4: 1.5e-4, 3e-3: 6e-3}
TEST_SEED = 20261210


def matched_config(reference: TrainConfig, width: int, loops: int) -> TrainConfig:
    """Spend no more than the reference FLOPs, losing less than one optimizer update."""
    unit = replace(reference, width=width, loops=loops, budget=reference.blocks * loops,
                   evaluations=1)
    steps = math.floor(training_flops(reference) / training_flops(unit))
    return replace(unit, budget=steps * unit.blocks * loops, evaluations=reference.evaluations)


def study_plan(smoke: bool = False) -> dict:
    widths, budgets, pools = ((16, 32), (48, 96), (8, 32)) if smoke else (
        (128, 256), (96_000, 192_000), (32_768, 262_144))
    base = (TrainConfig(digits=3, width=16, heads=2, batch_size=4, evaluations=1,
                        eval_per_bucket=3) if smoke else TrainConfig(digits=8, cuda_graph=True))
    parameters = {width: sum(p.numel() for p in LoopedTransformer(
        width, base.heads, base.blocks, 1).parameters()) for width in widths}
    cells = []
    for budget in budgets:
        reference = replace(base, budget=budget)
        for width in widths:
            for loops in (1, 3):
                config = matched_config(reference, width, loops)
                cells.append({"id": f"w{width}-l{loops}-C{budget}-p0",
                              "reference_budget": budget, "target_flops": training_flops(reference),
                              "parameters": parameters[width], "config": asdict(config)})
    online = cells[-1]
    for size in pools:
        config = replace(TrainConfig(**online["config"]), train_pool_size=size)
        cells.append({**online, "id": f"w{widths[-1]}-l3-C{budgets[-1]}-p{size}",
                      "config": asdict(config)})
    return {"version": 1, "smoke": smoke, "widths": list(widths),
            "reference_budgets": list(budgets), "pool_sizes": list(pools),
            "grid": list(GRID), "edge": {str(k): v for k, v in EDGE.items()},
            "selection_seeds": [100] if smoke else [100, 101, 102],
            "confirmation_seeds": [201, 202] if smoke else [201, 202, 203, 204, 205],
            "validation_seed": EVAL_SEED, "test_seed": TEST_SEED,
            "test_per_bucket": 3 if smoke else 400,
            "decision": {"mean_gap_points": THRESHOLD, "positive_seeds": AGREEING_SEEDS,
                         "floor_pct": 2, "ceiling_pct": 98, "learned_validation_c0_pct": 90},
            "selection_cascades": list(range(base.digits)),
            "primary_cascades": list(range(2, base.digits)), "cells": cells}


def cell_fields(cell: dict) -> dict:
    config = TrainConfig(**cell["config"])
    actual = training_flops(config)
    return {"cell": cell["id"], "width": config.width, "parameters": cell["parameters"],
            "loops": config.loops, "digits": config.digits, "reference_budget": cell["reference_budget"],
            "heads": config.heads, "answer_format": config.answer_format, "cuda_graph": config.cuda_graph,
            "train_pool_size": config.train_pool_size, "block_steps": config.budget,
            "steps": config.steps, "sampled_examples": config.steps * config.batch_size,
            "target_flops": cell["target_flops"], "approx_training_flops": actual,
            "compute_shortfall_pct": 100 * (cell["target_flops"] - actual) / cell["target_flops"]}


def run_config(cell: dict, lr: float, seed: int) -> TrainConfig:
    return replace(TrainConfig(**cell["config"]), lr=lr, init_seed=seed, data_seed=seed)


def run_directory(root: Path, plan: dict, config: TrainConfig, selection: bool = False) -> Path:
    group = "exp9-smoke" if plan["smoke"] else "exp9"
    if config.train_pool_size:
        group += "-pools"
    if selection:
        group += "-select"
    return root / "runs" / group / run_name(config)


def freeze(path: Path, value: dict) -> None:
    """Never silently change a plan or rate selection during a restart."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"{path} differs from the frozen study; do not overwrite it")
        return
    temporary = path.with_suffix(".tmp")
    write_json(temporary, value)
    temporary.replace(path)


@contextmanager
def study_lock(path: Path) -> Iterator[None]:
    try:
        file = path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise RuntimeError(f"Study lock exists: {path}. Verify its owner has stopped before "
                           "removing a stale lock; do not run two copies.") from error
    with file:
        file.write(f"pid={os.getpid()}\n")
    try:
        yield
    finally:
        path.unlink()


def verify_source(source: dict, device: torch.device) -> None:
    if environment(device) != source:
        raise ValueError("Source commit, working tree or runtime changed; resume from the "
                         "same pinned worktree and environment")


def checked_buckets(buckets: dict, config: TrainConfig, count: int) -> dict[int, float]:
    if set(buckets) != {str(k) for k in range(config.digits + 1)}:
        raise ValueError("Unexpected cascade buckets")
    for bucket in buckets.values():
        bits = bucket["outcomes"]
        if (bucket["n"] != count or len(bits) != count or set(bits) - {"0", "1"}
                or bits.count("1") != bucket["correct"]
                or bucket["accuracy"] != bucket["correct"] / count):
            raise ValueError("Inconsistent bucket counts, outcomes or accuracy")
    return {int(k): 100 * v["accuracy"] for k, v in buckets.items()}


def read_record(run: Path, config: TrainConfig, source: dict) -> dict:
    paths = [run / name for name in ("metrics.json", "failed.json") if (run / name).exists()]
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one completed result in {run}")
    record = json.loads(paths[0].read_text(encoding="utf-8"))
    if TrainConfig(**record["config"]) != config or record["environment"] != source:
        raise ValueError(f"Config or provenance mismatch in {run}")
    failed = paths[0].name == "failed.json"
    if not failed:
        if (record["steps"] != config.steps or record["history"][-1]["step"] != config.steps
                or record["approx_training_flops"] != training_flops(config)
                or record["sampled_examples"] != config.steps * config.batch_size
                or not (run / "checkpoint.pt").is_file()):
            raise ValueError(f"Incomplete training budget or checkpoint in {run}")
        if hashlib.sha256((run / "checkpoint.pt").read_bytes()).hexdigest() != record["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint in {run}; do not reuse its metrics")
        checked_buckets(record["validation"]["buckets"], config, config.eval_per_bucket)
    return {**record, "failed": failed, "record_path": paths[0]}


def validation_score(record: dict, config: TrainConfig) -> dict[int, float]:
    if record["failed"]:
        return {k: 0.0 for k in range(config.digits + 1)}
    return checked_buckets(record["validation"]["buckets"], config, config.eval_per_bucket)


def test_score(run: Path, config: TrainConfig, plan: dict) -> tuple[dict[int, float], dict]:
    report = json.loads((run / "eval-test.json").read_text(encoding="utf-8"))
    if (report["split"] != "test" or report["per_bucket"] != plan["test_per_bucket"]
            or report["eval_seed"] != plan["test_seed"] or report["trained_loops"] != config.loops
            or set(report["results"]) != {str(config.loops)}
            or report["checkpoint_sha256"] != hashlib.sha256((run / "checkpoint.pt").read_bytes()).hexdigest()):
        raise ValueError(f"Test evaluation does not match the frozen study: {run}")
    buckets = report["results"][str(config.loops)]["buckets"]
    return checked_buckets(buckets, config, plan["test_per_bucket"]), buckets


def ensure_run(root: Path, plan: dict, config: TrainConfig, source: dict, device: torch.device,
               log: Callable[[str], None], selection: bool = False) -> dict:
    verify_source(source, device)
    run = run_directory(root, plan, config, selection)
    if (run / "metrics.json").exists() or (run / "failed.json").exists():
        record = read_record(run, config, source)
        log(f"skip finished {run.name}")
        return record
    sweep(config, run.parent, [config.blocks], [config.loops], [config.budget], [config.lr],
          [config.init_seed], device, log, workers=1)
    verify_source(source, device)
    return read_record(run, config, source)


def pick_rate(scores: dict[float, list[float]]) -> float:
    return max(sorted(scores), key=lambda rate: (statistics.mean(scores[rate]), -rate))


def compare_cells(candidate: dict[int, dict[int, float]], baseline: dict[int, dict[int, float]],
                  cascades: list[int]) -> dict:
    if not candidate or set(candidate) != set(baseline):
        raise ValueError("Both cells must contain the same confirmation seeds")
    seeds = sorted(candidate)
    gaps = [statistics.mean(candidate[s][k] - baseline[s][k] for k in cascades) for s in seeds]
    mean = statistics.mean(gaps)
    agreeing = sum(gap > 0 for gap in gaps)
    means = [statistics.mean(arm[s][k] for s in seeds)
             for arm in (candidate, baseline) for k in cascades]
    saturated = all(value >= 98 for value in means) or all(value <= 2 for value in means)
    supported = mean >= THRESHOLD and agreeing >= AGREEING_SEEDS
    opposite = mean <= -THRESHOLD and sum(gap < 0 for gap in gaps) >= AGREEING_SEEDS
    return {"seeds": seeds, "gaps": gaps, "mean": mean, "agreeing": agreeing,
            "verdict": "uninformative" if saturated else "supported" if supported
            else "baseline better" if opposite else "not supported"}


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_rates(root: Path, results: Path, plan: dict, source: dict, device: torch.device,
                 log: Callable[[str], None]) -> dict:
    choices, rows = {}, []
    for cell in plan["cells"]:
        scores: dict[float, list[float]] = {}
        evidence = {}

        def candidate(rate: float) -> None:
            scores[rate] = []
            for seed in plan["selection_seeds"]:
                config = run_config(cell, rate, seed)
                record = ensure_run(root, plan, config, source, device, log, selection=True)
                accuracy = validation_score(record, config)
                macro = statistics.mean(accuracy[k] for k in plan["selection_cascades"])
                scores[rate].append(macro)
                path = record["record_path"]
                evidence[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append({**cell_fields(cell), "seed": seed, "lr": rate,
                             "status": "diverged" if record["failed"] else "done",
                             "validation_selection_mean": macro,
                             **{f"validation_c{k}": v for k, v in accuracy.items()}})

        for rate in GRID:
            candidate(rate)
        first = pick_rate(scores)
        if first in EDGE:
            log(f"Grid edge: {cell['id']} picked {first:g}; adding {EDGE[first]:g} once")
            candidate(EDGE[first])
        selected = pick_rate(scores)
        choices[cell["id"]] = {"lr": selected, "initial_lr": first,
                               "tried": sorted(scores),
                               "boundary": selected in (min(scores), max(scores)),
                               "selection_sha256": evidence}
        log(f"Selected {cell['id']}: lr={selected:g}, "
            f"validation={statistics.mean(scores[selected]):.3f}%")
    freeze(results / "learning-rates.json", choices)
    write_rows(results / "selection-validation.csv", rows)
    return choices


def write_results(root: Path, results: Path, plan: dict, source: dict, choices: dict) -> None:
    rows, ripple_rows = [], []
    test: dict[str, dict[int, dict[int, float]]] = defaultdict(dict)
    learned: dict[str, int] = defaultdict(int)
    example_config = TrainConfig(**plan["cells"][0]["config"])
    problems = evaluation_set("test", example_config.digits, plan["test_per_bucket"], plan["test_seed"])
    ripple_indices = {(cascade, ripple): [i for i, p in enumerate(bucket) if p.ripple == ripple]
                      for cascade, bucket in problems.items() for ripple in range(cascade + 1)}
    for cell in plan["cells"]:
        for seed in plan["confirmation_seeds"]:
            config = run_config(cell, choices[cell["id"]]["lr"], seed)
            run = run_directory(root, plan, config)
            record = read_record(run, config, source)
            validation = validation_score(record, config)
            if record["failed"]:
                accuracy, buckets = validation, None
            else:
                accuracy, buckets = test_score(run, config, plan)
            test[cell["id"]][seed] = accuracy
            learned[cell["id"]] += validation[0] >= 90.0
            rows.append({**cell_fields(cell), "seed": seed, "lr": config.lr,
                         "test_seed": plan["test_seed"], "test_per_bucket": plan["test_per_bucket"],
                         "status": "diverged" if record["failed"] else "done",
                         "completed_steps": None if record["failed"] else record["history"][-1]["step"],
                         "actual_example_draws": record.get("sampled_examples"),
                         "train_seconds": record.get("train_seconds"),
                         "cuda_graph_setup_seconds": record.get("cuda_graph_setup_seconds"),
                         "data_setup_seconds": record.get("data_setup_seconds"),
                         "peak_allocated_mib": record.get("peak_allocated_mib"),
                         "checkpoint_sha256": record.get("checkpoint_sha256"),
                         "data_pool_sha256": record.get("data_pool_sha256"),
                         "data_pool_unique_seen": record.get("data_pool_unique_seen"),
                         "validation_c0": validation[0],
                         "primary_accuracy": statistics.mean(accuracy[k] for k in plan["primary_cascades"]),
                         **{f"test_c{k}": v for k, v in accuracy.items()}})
            for (cascade, ripple), indices in ripple_indices.items():
                if indices:
                    correct = (sum(buckets[str(cascade)]["outcomes"][i] == "1" for i in indices)
                               if buckets is not None else 0)
                    ripple_rows.append({"cell": cell["id"], "seed": seed, "cascade": cascade,
                                        "ripple": ripple, "n": len(indices), "correct": correct,
                                        "accuracy": correct / len(indices),
                                        "status": "diverged" if record["failed"] else "done"})
    write_rows(results / "test.csv", rows)
    write_rows(results / "ripple.csv", ripple_rows)
    title = "Experiment 9: width, loops, compute and data diversity"
    lines = [f"# {'SMOKE TEST ONLY - ' if plan['smoke'] else ''}{title}", "",
             f"Source commit: `{source['git_commit']}`. Test seed: {plan['test_seed']}; "
             f"{plan['test_per_bucket']} problems per cascade. "
             f"Confirmation seeds: {plan['confirmation_seeds']}.", "",
             "Primary accuracy is the unweighted mean over test cascades "
             f"{plan['primary_cascades']}; the all-9s final bucket is excluded. "
             "These are arithmetic exact-match scores, not general LLM reasoning.", "",
             "## Pre-registered comparisons", ""]
    high = plan["reference_budgets"][-1]
    width = plan["widths"][-1]
    online = f"w{width}-l3-C{high}-p0"
    comparisons = [("H13: three loops minus one, wider model / high compute",
                    online, f"w{width}-l1-C{high}-p0"),
                   ("H14: large pool minus small pool, wider model / three loops / high compute",
                    f"w{width}-l3-C{high}-p{plan['pool_sizes'][-1]}",
                    f"w{width}-l3-C{high}-p{plan['pool_sizes'][0]}")]
    for label, proposed, baseline in comparisons:
        result = compare_cells(test[proposed], test[baseline], plan["primary_cascades"])
        lines += gap_lines(label, result)
        if min(learned[proposed], learned[baseline]) < 4:
            lines.append("  - **Learning-limited:** fewer than 4/5 seeds in at least one arm "
                         "reached final validation cascade-0 >= 90%; do not call this a "
                         "reasoning-specific advantage.")
    lines += ["", "## All cells (means over confirmation seeds)", "",
              "| Cell | Parameters | Planned steps | Planned draws | LR | Primary accuracy (%) | "
              "95% t-interval | Learned seeds | Rate at edge |",
              "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    for cell in plan["cells"]:
        values = [statistics.mean(acc[k] for k in plan["primary_cascades"])
                  for acc in test[cell["id"]].values()]
        low, high_interval = interval(values)
        fields = cell_fields(cell)
        choice = choices[cell["id"]]
        lines.append(f"| {cell['id']} | {cell['parameters']:,} | {fields['steps']:,} | "
                     f"{fields['sampled_examples']:,} | {choice['lr']:g} | "
                     f"{statistics.mean(values):.2f} | [{low:.2f}, {high_interval:.2f}] | "
                     f"{learned[cell['id']]}/{len(values)} | {choice['boundary']} |")
    lines += ["", "## Descriptive loop gaps (not additional confirmatory tests)", ""]
    for width in plan["widths"]:
        for budget in plan["reference_budgets"]:
            result = compare_cells(test[f"w{width}-l3-C{budget}-p0"],
                                   test[f"w{width}-l1-C{budget}-p0"],
                                   plan["primary_cascades"])
            low, high_interval = interval(result["gaps"])
            lines.append(f"- Width {width}, reference budget {budget:,}: {result['mean']:+.2f} "
                         f"points [{low:+.2f}, {high_interval:+.2f}]; "
                         f"{result['agreeing']}/{len(result['seeds'])} positive seeds.")
    failed = [f"{row['cell']} seed {row['seed']}" for row in rows if row["status"] == "diverged"]
    lines += ["", "## Interpretation limits", "",
              "- FLOPs are estimated matmul training FLOPs, not measured hardware operations; "
              "larger models and more loops receive fewer optimizer updates and example draws.",
              "- The pool comparison holds updates and compute fixed; it changes unique-pair "
              "availability and rare-example coverage, with nested pools within each seed.",
              "- The online pool reference is reused from the main grid, not a replication.",
              "- Intervals measure training-seed variability conditional on one test sample, "
              "are unadjusted for multiplicity, and are not the decision rule.",
              "- Two widths, two budgets and two loop counts cannot establish a scaling law "
              "or an optimal depth. Negative and learning-limited results are retained.",
              "- Diverged confirmations, scored zero: " + (", ".join(failed) if failed else "none") + ".",
              "", "![Scaling and data diversity](test.png)", ""]
    (results / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    plot_results(plan, test, results / "test.png")


def plot_results(plan: dict, test: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    def values(cell: dict) -> list[float]:
        return [statistics.mean(acc[k] for k in plan["primary_cascades"])
                for acc in test[cell["id"]].values()]

    for width in plan["widths"]:
        for loops in (1, 3):
            cells = [c for c in plan["cells"] if c["config"]["width"] == width
                     and c["config"]["loops"] == loops and not c["config"]["train_pool_size"]]
            axes[0].errorbar([c["target_flops"] / 1e12 for c in cells],
                            [statistics.mean(values(c)) for c in cells],
                            yerr=[statistics.stdev(values(c)) for c in cells],
                            marker="o", capsize=3, label=f"width {width}, {loops} loop(s)")
    pool_cells = [c for c in plan["cells"] if c["config"]["width"] == plan["widths"][-1]
                  and c["config"]["loops"] == 3 and c["reference_budget"] == plan["reference_budgets"][-1]]
    for index, cell in enumerate(pool_cells):
        points = values(cell)
        axes[1].plot([index] * len(points), points, ".", color="0.6")
        axes[1].errorbar(index, statistics.mean(points), yerr=statistics.stdev(points),
                        fmt="o", capsize=4, color="tab:blue")
    axes[0].set(xlabel="Target training compute (estimated TFLOPs)", title="Width x loops x compute")
    axes[0].legend(fontsize=8)
    axes[1].set_xticks(range(len(pool_cells)), [
        f"{c['config']['train_pool_size']:,}" if c["config"]["train_pool_size"] else "online"
        for c in pool_cells])
    axes[1].set(xlabel="Unique training pool (same updates / compute)", title="Data diversity")
    axes[0].set_ylabel("Test exact match on primary cascades (%)")
    for axis in axes:
        axis.set_ylim(-3, 103)
        axis.grid(alpha=0.25)
    figure.suptitle("Experiment 9" + (" - SMOKE TEST ONLY" if plan["smoke"] else "")
                    + " (error bars: seed standard deviation)")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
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
    plan = study_plan(args.smoke)
    if args.smoke and args.device == "cuda":
        for cell in plan["cells"]:
            cell["config"]["cuda_graph"] = True
    if args.plan:
        print(json.dumps({**plan, "computed_cells": [cell_fields(c) for c in plan["cells"]]}, indent=2))
        return
    device = resolve_device(args.device)
    source = environment(device)
    if not args.smoke and (device.type != "cuda" or source["git_dirty"] is not False
                           or source["git_commit"] is None):
        raise ValueError("Research runs require CUDA and a clean, pinned Git worktree")
    root = args.root.resolve()
    name = "exp9-smoke" if args.smoke else "exp9"
    results = root / "results" / ("experiment-9-smoke" if args.smoke else "experiment-9")
    log_path = root / "runs" / f"{name}-pipeline.log"
    results.mkdir(parents=True, exist_ok=True)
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
            choices = json.loads((results / "learning-rates.json").read_text(encoding="utf-8"))
            write_results(root, results, plan, source, choices)
            return
        keep_awake()
        count = len(plan["cells"])
        low = count * (len(GRID) * len(plan["selection_seeds"]) + len(plan["confirmation_seeds"]))
        high = low + count * len(plan["selection_seeds"])
        log(f"Stage 1: Experiment 9 rate selection; {count} cells; {low}-{high} total training runs")
        choices = select_rates(root, results, plan, source, device, log)
        log("Stage 2: selected rates on fresh confirmation seeds")
        for seed in plan["confirmation_seeds"]:
            for cell in plan["cells"]:
                config = run_config(cell, choices[cell["id"]]["lr"], seed)
                ensure_run(root, plan, config, source, device, log)
            log(f"Seed {seed} complete")
        log("Test split, scored once after every rate is frozen and all confirmation runs finish")
        for cell in plan["cells"]:
            for seed in plan["confirmation_seeds"]:
                verify_source(source, device)
                config = run_config(cell, choices[cell["id"]]["lr"], seed)
                run = run_directory(root, plan, config)
                record = read_record(run, config, source)
                if record["failed"]:
                    continue
                if not (run / "eval-test.json").exists():
                    evaluate_run(run, "test", device, plan["test_per_bucket"], eval_seed=plan["test_seed"])
                    log(f"Scored test: {run.name}")
                test_score(run, config, plan)
        verify_source(source, device)
        write_results(root, results, plan, source, choices)
        log(f"Done: {results.relative_to(root).as_posix()}/analysis.md")


if __name__ == "__main__":
    main()
