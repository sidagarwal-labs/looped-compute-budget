"""Factory order 177: adapt batch size to measured time and quality at fixed training FLOPs.

Read-only by default. --watch waits for Experiment 12 and an eligible local slot.
--smoke exercises the pipeline in an isolated temporary CPU workspace.
"""

import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Callable

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget import compute95, coverage, factory  # noqa: E402
from loopbudget.data import EVAL_SEED  # noqa: E402
from loopbudget.train import (TrainConfig, environment, evaluate_losses, evaluate_run,  # noqa: E402
                              resolve_device, run_name, sweep, timestamped_log, training_flops)
from run_experiment_6 import interval  # noqa: E402
from run_experiment_10 import (freeze, read_record, study_lock, test_score, validation_score,  # noqa: E402
                               verify_source, write_rows)
from run_experiment_11 import loss_score, sha256  # noqa: E402
import run_experiment_12 as previous  # noqa: E402


PREDECESSOR = "9c86663950396dac6ff8cbd55e9b9d49123447ce"
MIN_SPEEDUP = 1.10
QUALITY_MARGIN = 3.0
Log = Callable[[str], None]


def study_plan(smoke: bool = False) -> dict:
    base = (TrainConfig(digits=3, width=16, heads=2, loops=2, batch_size=4, budget=128,
                        eval_per_bucket=3, evaluations=2) if smoke else
            TrainConfig(digits=8, loops=2, budget=192_000, lr=0.003, cuda_graph=True))
    configs = [replace(base, batch_size=batch, budget=base.budget * base.batch_size // batch)
               for batch in ([4, 8] if smoke else [64, 128, 256, 512, 1024])]
    return {"smoke": smoke, "configs": [c.as_dict() for c in configs],
            "draws": base.steps * base.batch_size, "estimated_flops": training_flops(base),
            "pilot_seeds": [801, 802], "confirmation_seeds": [901, 902] if smoke else list(range(901, 906)),
            "test_seed": 20261216, "test_per_bucket": 4 if smoke else 400,
            "primary_cascades": list(range(2, base.digits)),
            "min_speedup": MIN_SPEEDUP, "quality_margin_points": QUALITY_MARGIN}


def verify_previous(root: Path) -> dict:
    """Only hand off a completed, reproducible study, never an interim report."""
    results = root / "results" / "experiment-12"
    frozen = json.loads((results / "plan.json").read_text(encoding="utf-8"))
    design, source = frozen["design"], frozen["source"]
    if (design != previous.study_plan() or source["git_commit"] != PREDECESSOR
            or source["git_dirty"] is not False):
        raise ValueError("Unexpected Experiment 12 design or source")
    rows = previous.collect(root, results, design, source)
    with (results / "test.csv").open(encoding="utf-8", newline="") as file:
        actual = list(csv.DictReader(file))
    expected = [{k: "" if v is None else str(v) for k, v in row.items()} for row in rows]
    if (len(rows) != len(design["cells"]) * len(design["confirmation_seeds"])
            or actual != expected or "INTERIM" in (results / "analysis.md").read_text(encoding="utf-8")):
        raise ValueError("Incomplete or inconsistent Experiment 12 evidence")
    return {"commit": PREDECESSOR, "test_sha256": sha256(results / "test.csv"), "rows": len(rows)}


def predecessor_hold(root: Path) -> str | None:
    runs = root / "runs"
    locks = sorted(p.name for p in runs.glob("exp*.lock"))
    if locks:
        return f"other study lock(s): {', '.join(locks)}"
    path = runs / "exp12-pipeline.log"
    if not path.is_file() or not path.read_text(encoding="utf-8").rstrip().endswith(
            "Done: results/experiment-12/analysis.md"):
        return "Experiment 12 has not reported final scoring"
    return None


def pilot_decision(rows: list[dict], incumbent: int, misses: int) -> dict:
    """Use only completed pilot validation and elapsed time to choose the next rung."""
    batch = rows[-1]["batch"]
    base = [r for r in rows if r["batch"] == rows[0]["batch"]]
    current = [r for r in rows if r["batch"] == batch]
    best = [r for r in rows if r["batch"] == incumbent]
    speedup = statistics.mean(r["wall_seconds"] for r in best) / statistics.mean(
        r["wall_seconds"] for r in current)
    gap = statistics.mean(r["validation_hard"] for r in current) - statistics.mean(
        r["validation_hard"] for r in base)
    learned = all(r["validation_c0"] >= 90 for r in current)
    improved = learned and gap >= -QUALITY_MARGIN and speedup >= MIN_SPEEDUP
    if improved:
        incumbent, misses = batch, 0
    elif batch != base[0]["batch"]:
        misses += 1
    stop = "learning limit" if not learned else "two misses" if misses >= 2 else None
    return {"batch": batch, "speedup_vs_incumbent": speedup, "validation_gap_vs_base": gap,
            "incumbent": incumbent, "consecutive_misses": misses, "stop": stop}


def measure(root: Path, plan: dict, config: TrainConfig, source: dict, device: torch.device,
            deadline: float, log: Log, *, pilot: bool, group: str = "exp13", reserve: float = 0) -> dict:
    if plan["smoke"]:
        group += "-smoke"
    folder = root / "runs" / (group + ("-pilot" if pilot else ""))
    run = folder / run_name(config)
    timing = run / "wall.json"
    verify_source(source, device)

    def checkpoint(line: str) -> None:
        log(line)
        if not plan["smoke"] and line.startswith("  step="):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{group} time limit reached")
            hold = factory.local_hold(root, training=True)
            if hold:
                raise RuntimeError(f"Stopped at validation checkpoint: {hold}")

    needs_gpu = not run.exists() or (not pilot and not all(
        (run / f).is_file() for f in ("eval-test.json", "eval-test-loss.json")))
    if needs_gpu and not plan["smoke"]:
        factory.wait_until_ready(lambda: factory.local_hold(root) or factory.published_hold(),
                                 deadline, log, poll=30, reserve=reserve)
        verify_source(source, device)
    if reserve and run.exists():
        raise ValueError(f"Unexpected existing trial at admission: {run.name}")
    if reserve and time.monotonic() + reserve >= deadline:
        raise factory.AdmissionTimeout("Insufficient wall time after verifying trial admission")
    if not run.exists():
        log(f"Stage {'pilot' if pilot else 'confirmation'}: batch {config.batch_size}, seed {config.init_seed}")
        started = time.perf_counter()
        sweep(config, folder, [config.blocks], [config.loops], [config.budget], [config.lr],
              [config.init_seed], device, checkpoint, workers=1)
        freeze(timing, {"seconds": time.perf_counter() - started})
    verify_source(source, device)
    record = read_record(run, config, source)
    if record["failed"]:
        if pilot and plan.get("diverged_pilots") == "exclude":
            log(f"Diverged pilot {run.name}: its rate is excluded from selection")
            return diverged_row(run, config, record)
        raise RuntimeError(f"Divergence at {run.name}; retained failure, no replacement")
    return measured_row(run, plan, config, record, pilot=pilot, score_on=device)


def diverged_row(run: Path, config: TrainConfig, record: dict) -> dict:
    """A registered pilot that diverged: kept as evidence, never selectable."""
    wall = json.loads((run / "wall.json").read_text(encoding="utf-8"))["seconds"]
    if not record["failed"] or not math.isfinite(wall) or wall <= 0:
        raise ValueError(f"Invalid diverged pilot record for {run.name}")
    return {"batch": config.batch_size, "seed": config.init_seed, "updates": config.steps,
            "estimated_flops": training_flops(config), "wall_seconds": wall, "diverged": True,
            "record_sha256": sha256(record["record_path"])}


def measured_row(run: Path, plan: dict, config: TrainConfig, record: dict, *, pilot: bool,
                 score_on: torch.device | None = None) -> dict:
    """Rebuild a row from disk. Only the training path may supply a device for missing scores."""
    timing = run / "wall.json"
    wall = json.loads(timing.read_text(encoding="utf-8"))["seconds"]
    if not math.isfinite(wall) or wall < record["train_seconds"] or wall <= 0:
        raise ValueError(f"Invalid run timing for {run.name}")
    validation = validation_score(record, config)
    hard = plan["primary_hops"] if config.is_pointer else plan["primary_cascades"]
    easy = "validation_one_hop" if config.is_pointer else "validation_c0"
    row = {"batch": config.batch_size, "seed": config.init_seed, "updates": config.steps,
           "draws": record["sampled_examples"], "estimated_flops": training_flops(config),
           "wall_seconds": wall, "train_seconds": record["train_seconds"],
           "examples_per_second": record["sampled_examples"] / wall,
           "peak_allocated_mib": record["peak_allocated_mib"],
           easy: validation[config.buckets[0]], "validation_hard": statistics.mean(validation[k] for k in hard),
           "record_sha256": sha256(record["record_path"])}
    if plan.get("policy") == coverage.POLICY:
        row["exposure"] = coverage.exposure(config, record)
    scale = plan.get("selection_metric") == "validation_loss"
    if scale:
        if record["block_applications"] != config.applications:
            raise ValueError("Measured depth disagrees with the frozen layout")
        if config.train_pool_size:
            seen = record["data_pool_unique_seen"]
            if not 0 < seen <= min(config.train_pool_size, row["draws"]):
                raise ValueError("Invalid measured training pool exposure")
            row.update(pool_unique_seen=seen, pool_sha256=record["data_pool_sha256"])
        if pilot:
            path = run / "eval-validation-loss.json"
            if score_on is not None and not path.exists():
                evaluate_losses(run, "validation", score_on, config.eval_per_bucket, EVAL_SEED)
            losses = loss_score(run, config, "validation", config.eval_per_bucket, EVAL_SEED)
            row.update(validation_loss=statistics.mean(losses[k] for k in hard),
                       validation_loss_sha256=sha256(path))
    if not pilot:
        count, seed = plan["test_per_bucket"], plan["test_seed"]
        if score_on is not None and not (run / "eval-test.json").exists():
            evaluate_run(run, "test", score_on, count, eval_seed=seed)
        if score_on is not None and not (run / "eval-test-loss.json").exists():
            evaluate_losses(run, "test", score_on, count, seed)
        accuracy = test_score(run, config, plan)
        losses = loss_score(run, config, "test", count, seed)
        row.update(test_hard=statistics.mean(accuracy[k] for k in hard),
                   test_loss=statistics.mean(losses[k] for k in hard),
                   test_sha256=sha256(run / "eval-test.json"),
                   loss_sha256=sha256(run / "eval-test-loss.json"))
        if config.is_pointer:
            row["by_hop"] = {str(k): accuracy[k] for k in config.buckets}
        elif scale:
            common = [k for k in hard if k <= 7]
            row.update(common_loss=statistics.mean(losses[k] for k in common),
                       common_accuracy=statistics.mean(accuracy[k] for k in common))
        if plan.get("compute95"):
            row["c95"] = compute95.profile(config, record)
    return row


def compare(confirmations: list[dict], seeds: list[int]) -> dict:
    batches = sorted({r["batch"] for r in confirmations})
    if len(batches) != 2 or len(confirmations) != 2 * len(seeds):
        raise ValueError("Expected two complete confirmation arms")
    base, candidate = [{r["seed"]: r for r in confirmations if r["batch"] == b} for b in batches]
    if sorted(base) != sorted(seeds) or base.keys() != candidate.keys():
        raise ValueError("Confirmation seeds do not pair")
    gaps = [candidate[s]["test_hard"] - base[s]["test_hard"] for s in seeds]
    ratios = [base[s]["wall_seconds"] / candidate[s]["wall_seconds"] for s in seeds]
    low, high = interval(gaps)
    learned = min(sum(r["validation_c0"] >= 90 for r in arm.values()) for arm in (base, candidate))
    supported = (statistics.median(ratios) >= MIN_SPEEDUP and sum(r > 1 for r in ratios) >= 4
                 and low >= -QUALITY_MARGIN and learned >= 4)
    return {"batch": batches[1], "median_speedup": statistics.median(ratios),
            "faster_pairs": sum(r > 1 for r in ratios), "mean_test_gap": statistics.mean(gaps),
            "interval": [low, high], "min_learned": learned, "supported": supported}


def evidence_hashes(results: Path, confirmed: bool) -> dict[str, str]:
    files = ["plan.json", "selection.json", "pilots.csv", "analysis.md"]
    if confirmed:
        files.append("test.csv")
    return {name: sha256(results / name) for name in files}


def run_study(root: Path, plan: dict, source: dict, device: torch.device, prior: dict,
              deadline: float, log: Log) -> None:
    smoke = plan["smoke"]
    results = root / "results" / ("experiment-13-smoke" if smoke else "experiment-13")
    results.mkdir(parents=True, exist_ok=True)
    freeze(results / "plan.json", {"design": plan, "source": source, "previous": prior})
    configs = {c["batch_size"]: TrainConfig(**c) for c in plan["configs"]}
    baseline = incumbent = min(configs)
    pilots, decisions = [], []
    misses = 0
    for batch, config in configs.items():
        for seed in plan["pilot_seeds"]:
            pilots.append(measure(root, plan, replace(config, init_seed=seed, data_seed=seed),
                                  source, device, deadline, log, pilot=True))
        decision = pilot_decision(pilots, incumbent, misses)
        decisions.append(decision)
        incumbent, misses = decision["incumbent"], decision["consecutive_misses"]
        freeze(results / f"pilot-{batch}.json", {"rows": pilots[-len(plan['pilot_seeds']):],
                                                "decision": decision})
        write_rows(results / "pilots.csv", pilots)
        log(f"Evaluated batch {batch}: {decision['speedup_vs_incumbent']:.2f}x, "
            f"validation gap {decision['validation_gap_vs_base']:+.2f} points; keep batch {incumbent}")
        if decision["stop"] and not smoke:
            break
    reason = decisions[-1]["stop"] or "registered batch ceiling"
    if smoke:
        incumbent = max(configs)  # Exercise confirmation even on untrained smoke models.
    freeze(results / "selection.json", {"batch": incumbent, "stop": reason, "decisions": decisions})
    lines = [f"# {'SMOKE ONLY - ' if smoke else ''}Experiment 13: batch efficiency", "",
             f"Source `{source['git_commit']}`. Fixed {plan['draws']:,} training draws per run. "
             "Wall time includes setup, training, validation and saving, not held-out scoring.", "",
             "| Batch | Mean wall s | Examples/s | Speed vs prior best | Validation gap (points) | Retained batch |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for d in decisions:
        seconds = statistics.mean(r["wall_seconds"] for r in pilots if r["batch"] == d["batch"])
        lines.append(f"| {d['batch']} | {seconds:.2f} | {plan['draws'] / seconds:,.0f} | "
                     f"{d['speedup_vs_incumbent']:.2f}x | "
                     f"{d['validation_gap_vs_base']:+.2f} | {d['incumbent']} |")
    lines += ["", f"Exploration stopped: {reason}. Pilot scores are validation only.", ""]
    result = None
    if incumbent != baseline:
        rows = []
        for i, seed in enumerate(plan["confirmation_seeds"]):
            for batch in ((baseline, incumbent) if i % 2 == 0 else (incumbent, baseline)):
                config = replace(configs[batch], init_seed=seed, data_seed=seed)
                rows.append(measure(root, plan, config, source, device, deadline, log, pilot=False))
        result = compare(rows, plan["confirmation_seeds"])
        write_rows(results / "test.csv", rows)
        low, high = result["interval"]
        lines += [f"Batch {incumbent} vs {baseline}: median {result['median_speedup']:.2f}x "
                  f"({result['faster_pairs']}/{len(plan['confirmation_seeds'])} faster), "
                  f"test accuracy gap {result['mean_test_gap']:+.2f} points, "
                  f"paired 95% interval [{low:+.2f}, {high:+.2f}].", ""]
    if result and result["supported"] and not smoke:
        lines.append("Efficiency criterion met. Next: test transfer on a longer task before adoption.")
    else:
        lines.append("No confirmed efficiency gain. Retain the baseline; investigate update loss or data preparation.")
    lines += ["", "One task, fixed rate, shared machine. Larger batches change the number of updates. "
              "No historical results or default training settings were changed.", ""]
    verify_source(source, device)
    (results / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    freeze(results / "complete.json", {"result": result, "sha256": evidence_hashes(results, result is not None)})
    log(f"Done: {results.relative_to(root).as_posix()}/analysis.md")


def watch(root: Path, log: Log) -> None:
    runs = root / "runs"
    pin = environment(torch.device("cpu"))
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                     cwd=CODE_ROOT, text=True).strip()
    if not pin["git_commit"] or pin["git_dirty"] is not False or CODE_ROOT == root or branch != "HEAD":
        raise ValueError("Use a separate clean pinned code worktree and --root for the shared outputs")
    results = root / "results" / "experiment-13"
    if (results / "complete.json").exists():
        complete = json.loads((results / "complete.json").read_text(encoding="utf-8"))
        if complete["sha256"] != evidence_hashes(results, complete["result"] is not None):
            raise ValueError("Changed Experiment 13 results; do not repeat the campaign")
        log("Done: Experiment 13 already completed; no repeated work")
        return
    factory.wait_until_ready(lambda: predecessor_hold(root) or factory.published_hold()
                             or factory.local_hold(root), time.monotonic() + 36 * 3600, log)
    # The standalone screen and the registered predecessor also take exp12.lock.
    with study_lock(runs / "exp12.lock"), study_lock(runs / "exp13.lock"):
        verify_source(pin, torch.device("cpu"))
        prior = verify_previous(root)
        device = resolve_device("cuda")
        run_study(root, study_plan(), environment(device), device, prior,
                  time.monotonic() + 4 * 3600, log)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    torch.set_num_threads(1)
    if args.plan:
        print(json.dumps(study_plan(), indent=2))
    elif args.smoke:
        with tempfile.TemporaryDirectory(prefix="loopbudget-exp13-") as directory:
            device = torch.device("cpu")
            run_study(Path(directory), study_plan(True), environment(device), device, {},
                      time.monotonic() + 600, print)
    elif args.watch:
        log = timestamped_log(root / "runs" / "exp13-pipeline.log")
        with study_lock(root / "runs" / "research-factory.lock"):
            try:
                watch(root, log)
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
                log(f"Stopped: {error}")
                raise
    else:
        print(json.dumps({"factory_hold": factory.published_hold(), "local_hold": factory.local_hold(root),
                          "study_hold": predecessor_hold(root),
                          "controller_lock": (root / "runs" / "research-factory.lock").exists(),
                          "completed": (root / "results" / "experiment-13" / "complete.json").exists()}))


if __name__ == "__main__":
    main()
