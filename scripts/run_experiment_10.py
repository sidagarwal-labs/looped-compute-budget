"""Compare model widths after equal optimizer updates on eight-digit addition.

See docs/protocol-10.md. Run from a clean, pinned worktree; --root selects where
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
from run_experiment_6 import interval, plt  # noqa: E402

WIDTHS = (128, 256)
STEPS = 48_000
GRID = (3e-4, 1e-3, 3e-3, 6e-3)
EDGE = {3e-4: 1.5e-4, 6e-3: 1.2e-2}
TEST_SEED = 20261211


def study_plan(smoke: bool = False) -> dict:
    if smoke:
        widths = (16, 32)
        base = TrainConfig(digits=3, width=16, heads=2, batch_size=4, budget=24,
                           evaluations=3, eval_per_bucket=3)
        steps = base.steps
        grid = (3e-4, 1e-3)
        selection_seeds, confirmation_seeds = [301], [401, 402]
        test_per_bucket = 4
    else:
        widths = WIDTHS
        base = TrainConfig(digits=8, width=128, loops=1, budget=STEPS * 2,
                           cuda_graph=True)
        steps = base.steps
        grid = GRID
        selection_seeds, confirmation_seeds = [301, 302, 303], [401, 402, 403, 404, 405]
        test_per_bucket = 400
    cells = []
    for width in widths:
        config = replace(base, width=width, loops=1, budget=steps * base.blocks,
                         evaluations=base.evaluations)
        params = sum(p.numel() for p in LoopedTransformer(
            width, config.heads, config.blocks, 1).parameters())
        cells.append({"id": f"w{width}-l1-S{steps}", "width": width,
                      "parameters": params, "config": asdict(config)})
    return {"version": 1, "smoke": smoke, "widths": list(widths), "steps": steps,
            "grid": list(grid),
            "edge": {str(k): v for k, v in ({} if smoke else EDGE).items()},
            "selection_seeds": selection_seeds,
            "confirmation_seeds": confirmation_seeds, "validation_seed": EVAL_SEED,
            "test_seed": TEST_SEED, "test_per_bucket": test_per_bucket,
            "selection_cascades": list(range(base.digits)),
            "primary_cascades": list(range(2, base.digits)),
            "decision": {"mean_gap_points": THRESHOLD, "positive_seeds": AGREEING_SEEDS,
                         "learning_c0_pct": 90,
                         "learning_seed_minimum": min(4, len(confirmation_seeds))},
            "cells": cells}


def cell_fields(cell: dict) -> dict:
    config = TrainConfig(**cell["config"])
    return {"cell": cell["id"], "width": cell["width"], "parameters": cell["parameters"],
            "loops": config.loops, "digits": config.digits, "heads": config.heads,
            "answer_format": config.answer_format, "cuda_graph": config.cuda_graph,
            "optimizer_steps": config.steps, "example_draws": config.steps * config.batch_size,
            "estimated_training_flops": training_flops(config)}


def run_config(cell: dict, lr: float, seed: int) -> TrainConfig:
    return replace(TrainConfig(**cell["config"]), lr=lr, init_seed=seed, data_seed=seed)


def run_directory(root: Path, plan: dict, config: TrainConfig, selection: bool = False) -> Path:
    name = "exp10-smoke" if plan["smoke"] else "exp10"
    if selection:
        name += "-select"
    return root / "runs" / name / run_name(config)


def freeze(path: Path, value: dict) -> None:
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
        outcomes = bucket["outcomes"]
        if (bucket["n"] != count or len(outcomes) != count or set(outcomes) - {"0", "1"}
                or outcomes.count("1") != bucket["correct"]
                or bucket["accuracy"] != bucket["correct"] / count):
            raise ValueError("Inconsistent bucket counts, outcomes or accuracy")
    return {int(key): 100 * value["accuracy"] for key, value in buckets.items()}


def read_record(run: Path, config: TrainConfig, source: dict) -> dict:
    paths = [run / name for name in ("metrics.json", "failed.json") if (run / name).exists()]
    if len(paths) != 1:
        raise ValueError(f"Expected exactly one completed result in {run}")
    path = paths[0]
    record = json.loads(path.read_text(encoding="utf-8"))
    if TrainConfig(**record["config"]) != config or record["environment"] != source:
        raise ValueError(f"Config or provenance mismatch in {run}")
    failed = path.name == "failed.json"
    if not failed:
        if (record["steps"] != config.steps or record["history"][-1]["step"] != config.steps
                or record["approx_training_flops"] != training_flops(config)
                or record["sampled_examples"] != config.steps * config.batch_size
                or not (run / "checkpoint.pt").is_file()):
            raise ValueError(f"Incomplete training budget or checkpoint in {run}")
        checkpoint = hashlib.sha256((run / "checkpoint.pt").read_bytes()).hexdigest()
        if checkpoint != record["checkpoint_sha256"]:
            raise ValueError(f"Changed checkpoint in {run}; do not reuse its metrics")
        checked_buckets(record["validation"]["buckets"], config, config.eval_per_bucket)
    return {**record, "failed": failed, "record_path": path}


def validation_score(record: dict, config: TrainConfig) -> dict[int, float]:
    if record["failed"]:
        return {key: 0.0 for key in range(config.digits + 1)}
    return checked_buckets(record["validation"]["buckets"], config, config.eval_per_bucket)


def ensure_run(root: Path, plan: dict, config: TrainConfig, source: dict,
               device: torch.device, log: Callable[[str], None],
               selection: bool = False) -> dict:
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


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_rates(root: Path, results: Path, plan: dict, source: dict,
                 device: torch.device, log: Callable[[str], None]) -> dict:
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
                macro = statistics.mean(accuracy[key] for key in plan["selection_cascades"])
                scores[rate].append(macro)
                path = record["record_path"]
                evidence[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
                rows.append({**cell_fields(cell), "seed": seed, "lr": rate,
                             "status": "diverged" if record["failed"] else "done",
                             "validation_selection_mean": macro,
                             **{f"validation_c{k}": v for k, v in accuracy.items()}})

        for rate in plan["grid"]:
            candidate(rate)
        initial = pick_rate(scores)
        edge = {float(key): value for key, value in plan["edge"].items()}
        if initial in edge:
            extension = edge[initial]
            log(f"Grid edge: {cell['id']} picked {initial:g}; adding {extension:g} once")
            candidate(extension)
        selected = pick_rate(scores)
        choices[cell["id"]] = {"lr": selected, "initial_lr": initial,
                               "tried": sorted(scores),
                               "boundary": selected in (min(scores), max(scores)),
                               "selection_sha256": evidence}
        log(f"Selected {cell['id']}: lr={selected:g}, "
            f"validation={statistics.mean(scores[selected]):.3f}%")
    freeze(results / "learning-rates.json", choices)
    write_rows(results / "selection-validation.csv", rows)
    return choices


def test_score(run: Path, config: TrainConfig, plan: dict) -> dict[int, float]:
    report = json.loads((run / "eval-test.json").read_text(encoding="utf-8"))
    checkpoint = hashlib.sha256((run / "checkpoint.pt").read_bytes()).hexdigest()
    if (report["split"] != "test" or report["per_bucket"] != plan["test_per_bucket"]
            or report["eval_seed"] != plan["test_seed"]
            or report["trained_loops"] != config.loops
            or set(report["results"]) != {str(config.loops)}
            or report["checkpoint_sha256"] != checkpoint):
        raise ValueError(f"Test evaluation does not match the frozen study: {run}")
    buckets = report["results"][str(config.loops)]["buckets"]
    return checked_buckets(buckets, config, plan["test_per_bucket"])


def compare(candidate: dict[int, float], baseline: dict[int, float]) -> dict:
    if not candidate or set(candidate) != set(baseline):
        raise ValueError("Both cells must contain the same confirmation seeds")
    seeds = sorted(candidate)
    gaps = [candidate[seed] - baseline[seed] for seed in seeds]
    mean = statistics.mean(gaps)
    if mean >= THRESHOLD and sum(value > 0 for value in gaps) >= AGREEING_SEEDS:
        verdict = "supported"
    elif mean <= -THRESHOLD and sum(value < 0 for value in gaps) >= AGREEING_SEEDS:
        verdict = "baseline better"
    else:
        verdict = "not supported"
    return {"seeds": seeds, "gaps": gaps, "mean": mean,
            "positive": sum(value > 0 for value in gaps), "verdict": verdict}


def write_results(root: Path, results: Path, plan: dict, source: dict, choices: dict) -> None:
    rows = []
    outcomes: dict[str, dict[int, float]] = defaultdict(dict)
    learned: dict[str, int] = defaultdict(int)
    for cell in plan["cells"]:
        for seed in plan["confirmation_seeds"]:
            config = run_config(cell, choices[cell["id"]]["lr"], seed)
            run = run_directory(root, plan, config)
            record = read_record(run, config, source)
            validation = validation_score(record, config)
            accuracy = validation if record["failed"] else test_score(run, config, plan)
            outcomes[cell["id"]][seed] = statistics.mean(
                accuracy[key] for key in plan["primary_cascades"])
            learned[cell["id"]] += validation[0] >= 90
            rows.append({**cell_fields(cell), "seed": seed, "lr": config.lr,
                         "test_seed": plan["test_seed"],
                         "test_per_bucket": plan["test_per_bucket"],
                         "status": "diverged" if record["failed"] else "done",
                         "validation_c0": validation[0],
                         "primary_accuracy": outcomes[cell["id"]][seed],
                         **{f"test_c{k}": value for k, value in accuracy.items()}})
    write_rows(results / "test.csv", rows)

    candidate, baseline = outcomes[plan["cells"][1]["id"]], outcomes[plan["cells"][0]["id"]]
    result = compare(candidate, baseline)
    low, high = interval(result["gaps"])
    lines = [f"# {'SMOKE TEST ONLY - ' if plan['smoke'] else ''}Experiment 10: width at equal optimizer updates",
             "", f"Source commit: `{source['git_commit']}`. Test seed: {plan['test_seed']}; "
             f"{plan['test_per_bucket']} problems per cascade. Confirmation seeds: "
             f"{plan['confirmation_seeds']}.", "",
             f"Both widths received exactly {plan['steps']:,} optimizer updates, "
             f"{plan['steps'] * TrainConfig(**plan['cells'][0]['config']).batch_size:,} example draws, "
             "one loop and one training schedule. The wider model therefore uses more estimated "
             "training FLOPs. Primary accuracy is the unweighted mean over test cascades "
             f"{plan['primary_cascades']}; cascade 8 is excluded.", "",
             "## Pre-registered comparison", "",
             f"- H15: width {plan['widths'][1]} minus width {plan['widths'][0]}: "
             f"{result['mean']:+.2f} points, 95% interval [{low:+.2f}, {high:+.2f}], "
             f"{result['positive']}/{len(result['seeds'])} positive seeds. "
             f"Verdict: **{result['verdict']}**."]
    minimum = plan["decision"]["learning_seed_minimum"]
    if min(learned[cell["id"]] for cell in plan["cells"]) < minimum:
        total = len(plan["confirmation_seeds"])
        lines += ["", f"- **Learning-limited:** at least one width reached final validation "
                  f"cascade-0 >= 90% in fewer than {minimum}/{total} seeds; do not treat the "
                  "contrast as a capacity or reasoning-specific result."]
    lines += ["", "## Cell results", "",
              "| Width | Parameters | Updates | Example draws | LR | Primary accuracy (%) | "
              "95% t-interval | Learned seeds | Rate at edge |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |"]
    for cell in plan["cells"]:
        values = list(outcomes[cell["id"]].values())
        interval_low, interval_high = interval(values)
        config = TrainConfig(**cell["config"])
        choice = choices[cell["id"]]
        lines.append(f"| {cell['width']} | {cell['parameters']:,} | {config.steps:,} | "
                     f"{config.steps * config.batch_size:,} | {choice['lr']:g} | "
                     f"{statistics.mean(values):.2f} | [{interval_low:.2f}, {interval_high:.2f}] | "
                     f"{learned[cell['id']]}/{len(values)} | {choice['boundary']} |")
    lines += ["", "## Per-seed differences", ""]
    for seed, gap in zip(result["seeds"], result["gaps"]):
        lines.append(f"- Seed {seed}: {gap:+.2f} points.")
    lines += ["", "## Interpretation limits", "",
              "- This is an equal-update/data-draw comparison, not a compute-matched comparison; "
              "the wider model costs more estimated FLOPs.",
              "- The result covers two widths, one loop count, one task and one budget; it cannot "
              "establish a scaling law or optimal model size.",
              "- Intervals reflect training-seed variability conditional on one test sample and "
              "are descriptive, unadjusted intervals.",
              "", "![Equal-update width comparison](test.png)", ""]
    (results / "analysis.md").write_text("\n".join(lines), encoding="utf-8")

    figure, axis = plt.subplots(figsize=(6, 4))
    for seed in result["seeds"]:
        axis.plot([0, 1], [baseline[seed], candidate[seed]], marker="o", alpha=0.55)
    means = [statistics.mean(baseline.values()), statistics.mean(candidate.values())]
    axis.plot([0, 1], means, marker="D", linewidth=3, color="black", label="mean")
    axis.set_xticks([0, 1], [f"width {width}\n{cell['parameters']:,} params"
                             for width, cell in zip(plan["widths"], plan["cells"])])
    axis.set_ylabel("Test exact match on cascades 2-7 (%)")
    axis.set_title("Experiment 10: equal updates, one loop")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(results / "test.png", dpi=160)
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
    if args.plan:
        print(json.dumps({**plan, "computed_cells": [cell_fields(cell) for cell in plan["cells"]]},
                         indent=2))
        return
    device = resolve_device(args.device)
    source = environment(device)
    if not args.smoke and (device.type != "cuda" or source["git_dirty"] is not False
                           or source["git_commit"] is None):
        raise ValueError("Research runs require CUDA and a clean, pinned Git worktree")
    root = args.root.resolve()
    results = root / "results" / ("experiment-10-smoke" if args.smoke else "experiment-10")
    log_path = root / "runs" / ("exp10-smoke-pipeline.log" if args.smoke
                                else "exp10-pipeline.log")
    results.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    study_name = "exp10-smoke" if args.smoke else "exp10"
    with study_lock(root / "runs" / f"{study_name}.lock"):
        freeze(results / "plan.json", {"design": plan, "source": source})
        write_rows(results / "plan.csv", [cell_fields(cell) for cell in plan["cells"]])
        if args.write:
            choices = json.loads((results / "learning-rates.json").read_text(encoding="utf-8"))
            write_results(root, results, plan, source, choices)
            return
        keep_awake()
        log(f"Stage 1: Experiment 10 rate selection; {len(plan['cells'])} width cells")
        choices = select_rates(root, results, plan, source, device, log)
        log("Stage 2: selected rates on fresh confirmation seeds")
        for seed in plan["confirmation_seeds"]:
            for cell in plan["cells"]:
                config = run_config(cell, choices[cell["id"]]["lr"], seed)
                ensure_run(root, plan, config, source, device, log)
            log(f"Seed {seed} complete")
        log("Test split, scored once after rates are frozen and confirmations finish")
        for cell in plan["cells"]:
            for seed in plan["confirmation_seeds"]:
                verify_source(source, device)
                config = run_config(cell, choices[cell["id"]]["lr"], seed)
                run = run_directory(root, plan, config)
                record = read_record(run, config, source)
                if record["failed"]:
                    continue
                if not (run / "eval-test.json").exists():
                    evaluate_run(run, "test", device, plan["test_per_bucket"],
                                 eval_seed=plan["test_seed"])
                    log(f"Scored test: {run.name}")
                test_score(run, config, plan)
        verify_source(source, device)
        write_results(root, results, plan, source, choices)
        log(f"Done: {results.relative_to(root).as_posix()}/analysis.md")


if __name__ == "__main__":
    main()
