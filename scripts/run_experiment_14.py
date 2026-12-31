"""Experiment 14: train same-shaped runs together as one stacked model. Faster, and still faithful?

Read-only by default. --watch admits the study once the loop-law campaign has finished; queue it
with scripts/after_campaign.py so nothing heavy waits in memory. --watch --between-rounds instead
runs it at the campaign's next round boundary. --smoke exercises every stage in an isolated
temporary CPU workspace. Protocol: docs/protocol-14.md.
"""

import argparse
from dataclasses import replace
import gc
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget import campaign, ensemble, factory, looplaw  # noqa: E402
from loopbudget.train import (WSD_COOLDOWN, DivergedError, TrainConfig, environment,  # noqa: E402
                              resolve_device, run_name, timestamped_log, train)
from after_campaign import boundary_hold, campaign_hold  # noqa: E402
from run_experiment_10 import freeze, read_record, study_lock, verify_source, write_rows  # noqa: E402
from run_experiment_11 import sha256  # noqa: E402
from run_experiment_12 import run_config  # noqa: E402
import run_experiment_13 as efficiency  # noqa: E402


Log = efficiency.Log
# The first IsoFLOP slice of every core line, measured by the production trainer in H22.
REFERENCE_SHA256 = {
    81: {"plan": "9b315e6a4082ca956d3a96bf5d6cb7f01100e8793f24522982600a3b0388aa57",
         "selection": "c3a5d71fbdcb84f56ce979d72f1d8dbf2bdf34de5b795224607ae19dd54f3565",
         "complete": "acc7b71a807b57ed23468e8a76b4726f755545186b725dab3baed510c003fca1"},
    82: {"plan": "979a2f1260a563577c050e6cf680975a8fe9235b455ec7176d2ce440e6bfa5c6",
         "selection": "404805be1c61d23e7496a203225485fa05455e5f7332bf7e3f987c146e4640f5",
         "complete": "23fb681266a718cfd65a75e0406b4389cabc205ae99d86b6c224ff468a9c3d5c"},
    83: {"plan": "72f89535ba0c6970933381a43287b39bf5baddee2637e53b47d615f13860f338",
         "selection": "dba5d720313910428c289b408349dc4d457ffe2d800d7d972c65304a8e4d1c0b",
         "complete": "2a09c34447905f70c2fd38697ac7a12addb8357c7f18eeb61e0e4b878c9cb3e7"},
    84: {"plan": "74b44210c37629b0e3af714a0f08beae1ced4c45e26459c4d3af5dc4acb697fe",
         "selection": "118741ffc167e385aa417d1cb4285cc292040e538bbad11f6d894d2e76c3db34",
         "complete": "e3e6510e91ede38aea9bf14dd4413e9eccae134611e54c062c5f56e47dcdd6a2"},
    85: {"plan": "6ea528107d11346cbae409fbfab20e8174113f32b248c23b8653fe0c56e413f3",
         "selection": "dab2cd7c88c064ac601c88613d0cc597197dd4056318965d6dc12468601edcf2",
         "complete": "74d4e16cb33e10682b42ffdca91ab254a44150d0c27104bd227edf2ace151f8b"},
}
MAX_SHIFT = looplaw.MIN_SHIFT  # log2 units: a factor of 1.41 in the optimal loop count.
MAX_BIAS = 0.05  # Mean log ratio of held-out loss: about 5%.
FP16_SHIFT_MARGIN = 0.25
FP16_VERDICT_MARGIN = 1
FP16_BIAS_MARGIN = 0.05
MIN_SPEEDUP = 1.5
WSD_SHIFT_MARGIN = 0.25
WSD_LOSS_MARGIN = 0.05
STUDY_HOURS = 16
BOUNDARY_HOURS = 12  # Longest wait for the running campaign round to end; a round's window is 8 hours.
COMPILE_PYTHON = Path.home() / ".venvs" / "loopbudget-compile" / "Scripts" / "python.exe"
COMPILE_CACHE = Path.home() / ".ti"  # Deeper Triton cache paths exceed the Windows path limit.
ROW_KEYS = ("line", "loops", "mode", "precision", "members", "steps", "ms_per_member_update",
            "setup_seconds", "wall_seconds_per_member", "peak_allocated_mib", "skipped_updates", "status")


def study_plan(smoke: bool = False) -> dict:
    return {
        "smoke": smoke,
        "throughput": {"lines": ["A"] if smoke else list(looplaw.LINES), "loops": [1, 2] if smoke else [1, 4],
                       "members": [1, 3] if smoke else [1, 3, 6, 12],
                       "precisions": ["fp32"] if smoke else ["fp32", "fp16"],
                       "steps": 32 if smoke else 1024, "eval_per_bucket": 2 if smoke else 8, "seed": 14_000},
        "compile_probe": None if smoke else {"lines": ["A", "D"], "loops": [1, 4], "members": [1, 6],
                                             "precision": "fp16", "timeout_seconds": 1800},
        "reference_rounds": [81] if smoke else sorted(REFERENCE_SHA256),
        "reference_sha256": {} if smoke else {str(k): v for k, v in REFERENCE_SHA256.items()},
        "replica_precisions": ["fp32"] if smoke else ["fp32", "fp16"],
        "wsd_cooldown": WSD_COOLDOWN,
        "criteria": {"max_median_shift": MAX_SHIFT, "max_abs_log_loss_bias": MAX_BIAS,
                     "fp16_shift_margin": FP16_SHIFT_MARGIN, "fp16_verdict_margin": FP16_VERDICT_MARGIN,
                     "fp16_bias_margin": FP16_BIAS_MARGIN, "min_speedup": MIN_SPEEDUP,
                     "wsd_shift_margin": WSD_SHIFT_MARGIN, "wsd_log_loss_margin": WSD_LOSS_MARGIN},
        "hours": STUDY_HOURS,
    }


def throughput_config(plan: dict, line: str, loops: int) -> TrainConfig:
    settings = plan["throughput"]
    budget = settings["steps"] * 2 * loops
    if plan["smoke"]:
        return TrainConfig(digits=3, width=16, heads=2, loops=loops, batch_size=4, budget=budget,
                           evaluations=1, eval_per_bucket=settings["eval_per_bucket"])
    digits, width, _ = looplaw.LINES[line]
    return TrainConfig(digits=digits, width=width, loops=loops, budget=budget, lr=looplaw.RATES[width][1],
                       evaluations=1, eval_per_bucket=settings["eval_per_bucket"], cuda_graph=True)


def members(config: TrainConfig, count: int, seed: int) -> list[TrainConfig]:
    return [replace(config, init_seed=seed + k, data_seed=seed + k) for k in range(count)]


def release(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def checkpointer(root: Path, smoke: bool, deadline: float, log: Log) -> Log:
    def checkpoint(line: str) -> None:
        log(line)
        if not smoke and line.startswith("  step="):
            if time.monotonic() >= deadline:
                raise TimeoutError("Experiment 14 time limit reached")
            hold = factory.local_hold(root, training=True)
            if hold:
                raise RuntimeError(f"Stopped at validation checkpoint: {hold}")
    return checkpoint


def admit(root: Path, smoke: bool, source: dict, device: torch.device, deadline: float, log: Log) -> None:
    verify_source(source, device)
    if not smoke:
        factory.wait_until_ready(lambda: factory.local_hold(root) or factory.published_hold(),
                                 deadline, log, poll=5)
        verify_source(source, device)


def run_group(root: Path, folder: Path, configs: list[TrainConfig], source: dict, device: torch.device,
              precision: str, deadline: float, log: Log, *, smoke: bool) -> list[Path]:
    """Train one stacked group once. A group interrupted before every member recorded its wall
    time is discarded and retrained whole, as sweep() redoes a partial run."""
    runs = [folder / run_name(c) for c in configs]
    if all((run / "wall.json").is_file() for run in runs):
        return runs
    admit(root, smoke, source, device, deadline, log)
    for run in runs:
        if run.exists():
            log(f"Discarding interrupted group member {run.name}")
            shutil.rmtree(run)
    started = time.perf_counter()
    try:
        ensemble.train_group(configs, runs, device, checkpointer(root, smoke, deadline, log), precision=precision)
        seconds = (time.perf_counter() - started) / len(configs)
    finally:
        release(device)
    for run in runs:
        freeze(run / "wall.json", {"seconds": seconds, "members": len(configs), "precision": precision})
    verify_source(source, device)
    return runs


def timing_row(line: str, loops: int, mode: str, precision: str, count: int, metrics: dict | None = None,
               wall: float | None = None, status: str = "ok") -> dict:
    row = dict.fromkeys(ROW_KEYS)
    row.update(line=line, loops=loops, mode=mode, precision=precision, members=count, status=status)
    if metrics is not None:
        stacked = metrics.get("ensemble", {})
        row.update(steps=metrics["steps"], ms_per_member_update=1000 * metrics["train_seconds"] / metrics["steps"],
                   setup_seconds=stacked.get("setup_seconds", metrics.get("cuda_graph_setup_seconds")),
                   wall_seconds_per_member=wall, peak_allocated_mib=metrics["peak_allocated_mib"],
                   skipped_updates=stacked.get("skipped_updates"))
    return row


def throughput(root: Path, plan: dict, source: dict, device: torch.device, deadline: float, log: Log) -> list[dict]:
    """Stage 1: time per member update, production trainer against stacked groups of each size."""
    settings, smoke = plan["throughput"], plan["smoke"]
    base = root / "runs" / ("exp14-smoke-throughput" if smoke else "exp14-throughput")

    def cached(cell: Path, measure) -> dict:
        path = cell / "row.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        row = measure()
        freeze(path, row)
        return row

    def production(line: str, loops: int, mode: str) -> dict:
        config = members(throughput_config(plan, line, loops), 1, settings["seed"])[0]
        run = base / f"{line}-l{loops}-{mode}" / run_name(config)

        def measure() -> dict:
            admit(root, smoke, source, device, deadline, log)
            if run.exists():
                shutil.rmtree(run)
            log(f"Stage throughput: line {line}, {loops} loops, {mode}")
            started = time.perf_counter()
            try:
                metrics = train(config, run, device, checkpointer(root, smoke, deadline, log))
                return timing_row(line, loops, mode, "fp32", 1, metrics, time.perf_counter() - started)
            except DivergedError:
                return timing_row(line, loops, mode, "fp32", 1, status="diverged")
            finally:
                release(device)

        return cached(run.parent, measure)

    def stacked(line: str, loops: int, precision: str, count: int) -> dict:
        configs = members(throughput_config(plan, line, loops), count, settings["seed"])
        cell = base / f"{line}-l{loops}-{precision}-k{count}"

        def measure() -> dict:
            log(f"Stage throughput: line {line}, {loops} loops, {count} stacked members ({precision})")
            try:
                runs = run_group(root, cell, configs, source, device, precision, deadline, log, smoke=smoke)
            except torch.cuda.OutOfMemoryError:
                release(device)
                return timing_row(line, loops, "stacked", precision, count, status="out of memory")
            alive = [r for r in runs if (r / "metrics.json").exists()]
            if not alive:
                return timing_row(line, loops, "stacked", precision, count, status="diverged")
            metrics = json.loads((alive[0] / "metrics.json").read_text(encoding="utf-8"))
            wall = json.loads((alive[0] / "wall.json").read_text(encoding="utf-8"))["seconds"]
            return timing_row(line, loops, "stacked", precision, count, metrics, wall)

        return cached(cell, measure)

    cells = [(line, loops) for line in settings["lines"] for loops in settings["loops"]]
    rows = []
    for line, loops in cells:
        rows.append(production(line, loops, "production"))
        for precision in settings["precisions"]:
            for count in settings["members"]:
                rows.append(stacked(line, loops, precision, count))
                if rows[-1]["status"] == "out of memory":
                    break
    # Repeat the reference last to expose drift in machine speed across the stage.
    rows += [production(line, loops, "production-repeat") for line, loops in cells]
    return speedups(rows)


def speedups(rows: list[dict]) -> list[dict]:
    reference = {}
    for row in rows:
        if row["mode"].startswith("production") and row["status"] == "ok":
            reference.setdefault((row["line"], row["loops"]), []).append(row["ms_per_member_update"])
    result = []
    for row in rows:
        times = reference.get((row["line"], row["loops"]), [])
        ok = row["status"] == "ok" and len(times) == 2
        result.append({**row, "speedup": statistics.mean(times) / row["ms_per_member_update"] if ok else None})
    return result


def compile_probe(root: Path, plan: dict, source: dict, device: torch.device, deadline: float, log: Log) -> dict:
    """Run torch.compile in its own environment and process; any failure is recorded, not fatal."""
    settings = plan["compile_probe"]
    if settings is None:
        return {"status": "skipped"}
    if not COMPILE_PYTHON.is_file():
        return {"status": "unavailable", "reason": "no compile environment"}
    admit(root, plan["smoke"], source, device, deadline, log)
    log("Stage compile: probing torch.compile in a separate process")
    release(device)
    environ = {**os.environ, "TORCHINDUCTOR_CACHE_DIR": str(COMPILE_CACHE),
               "TRITON_CACHE_DIR": str(COMPILE_CACHE / "t"), "TORCHINDUCTOR_COMPILE_THREADS": "1"}
    try:
        done = subprocess.run([str(COMPILE_PYTHON), "-B", "-u", str(Path(__file__).resolve()),
                               "--probe-compile", "--root", str(root)], cwd=CODE_ROOT, env=environ,
                              capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=settings["timeout_seconds"])
    except subprocess.TimeoutExpired:
        return {"status": "unavailable", "reason": f"no result within {settings['timeout_seconds']} s"}
    found = [line for line in done.stdout.splitlines() if line.startswith("PROBE ")]
    if done.returncode or not found:
        return {"status": "unavailable", "reason": f"exit {done.returncode}: {done.stderr.strip()[-600:]}"}
    return {"status": "ok", "rows": json.loads(found[-1][len("PROBE "):])}


def probe_compile(plan: dict, log: Log) -> list[dict]:
    settings, device = plan["compile_probe"], resolve_device("cuda")
    rows = []
    with tempfile.TemporaryDirectory(prefix="loopbudget-exp14-compile-") as directory:
        for line in settings["lines"]:
            for loops in settings["loops"]:
                for count in settings["members"]:
                    configs = members(throughput_config(plan, line, loops), count, plan["throughput"]["seed"])
                    folder = Path(directory) / f"{line}-l{loops}-k{count}"
                    started = time.perf_counter()
                    results = ensemble.train_group(configs, [folder / run_name(c) for c in configs], device, log,
                                                   precision=settings["precision"], compiled=True)
                    wall = (time.perf_counter() - started) / count
                    survivor = next((r for r in results if r is not None), None)
                    rows.append(timing_row(line, loops, "compiled", settings["precision"], count, survivor, wall)
                                if survivor else
                                timing_row(line, loops, "compiled", settings["precision"], count, status="diverged"))
                    del results
                    release(device)
    return rows


def load_reference(root: Path, number: int) -> dict:
    folder = root / "results" / "campaign" / f"round-{number:02}"
    if {name: sha256(folder / f"{name}.json") for name in ("plan", "selection", "complete")} != REFERENCE_SHA256[number]:
        raise ValueError(f"Changed reference evidence in round {number}")
    plan, selection, complete = (json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                                 for name in ("plan", "selection", "complete"))
    if looplaw.design(plan["question"], number) != plan["design"]:
        raise ValueError(f"Round {number} no longer matches the registered loop-law design")
    return {"round": number, "label": "reference", "question": plan["question"], "design": plan["design"],
            "pilots": selection["pilots"], "selection": selection["selection"], "tests": complete["tests"],
            "outcome": complete["outcome"]}


def smoke_reference(root: Path, source: dict, device: torch.device, deadline: float, log: Log) -> dict:
    """A miniature slice measured by the production trainer, exactly as the campaign measures one."""
    question = looplaw._question("A", 1, [])
    plan = looplaw.design(question, 81, smoke=True)

    def trial(arm: str, rate: float, seed: int, pilot: bool) -> dict:
        config = run_config(plan["arms"][arm], rate, seed)
        return {"arm": arm, "lr": rate, **efficiency.measure(root, plan, config, source, device, deadline, log,
                                                             pilot=pilot, group=f"exp14-reference-{arm}")}

    pilots = [trial(arm, rate, seed, True) for seed in plan["pilot_seeds"]
              for arm, cell in plan["arms"].items() for rate in cell["rates"]]
    selection = campaign.select(plan, pilots)
    tests = [trial(arm, selection["rates"][arm], seed, False)
             for seed in plan["confirmation_seeds"] for arm in plan["arms"]]
    return {"round": 81, "label": "reference", "question": question, "design": plan, "pilots": pilots,
            "selection": selection, "tests": tests,
            "outcome": looplaw.outcome(question, tests, plan["confirmation_seeds"])}


def replicate(root: Path, reference: dict, precision: str, schedule: str, source: dict, device: torch.device,
              deadline: float, log: Log) -> dict:
    """Rerun one slice end to end with stacked groups: pilots per arm (one member per rate), the
    campaign's own rate selection, then confirmations per arm (one member per seed)."""
    plan, question, number = reference["design"], reference["question"], reference["round"]
    smoke = plan["smoke"]
    label = precision if schedule == "cosine" else f"{precision}-{schedule}"

    def config(arm: str, rate: float, seed: int) -> TrainConfig:
        return replace(run_config(plan["arms"][arm], rate, seed), schedule=schedule)

    def group(arm: str, configs: list[TrainConfig], pilot: bool) -> list[dict]:
        name = f"exp14-{label}-r{number:02}-{arm}" + ("-smoke" if smoke else "") + ("-pilot" if pilot else "")
        log(f"Stage replica {label}: round {number}, {arm}, {'pilots' if pilot else 'confirmations'}")
        runs = run_group(root, root / "runs" / name, configs, source, device, precision, deadline, log, smoke=smoke)
        rows = []
        for c, run in zip(configs, runs, strict=True):
            record = read_record(run, c, source)
            if not record["failed"]:
                row = efficiency.measured_row(run, plan, c, record, pilot=pilot, score_on=device)
            elif pilot:
                row = efficiency.diverged_row(run, c, record)
            else:
                wall = json.loads((run / "wall.json").read_text(encoding="utf-8"))["seconds"]
                row = {"seed": c.init_seed, "wall_seconds": wall, "diverged": True,
                       "record_sha256": sha256(record["record_path"])}
            rows.append({"arm": arm, "lr": c.lr, **row})
        return rows

    pilots = [row for arm, cell in plan["arms"].items()
              for row in group(arm, [config(arm, rate, seed) for seed in plan["pilot_seeds"]
                                     for rate in cell["rates"]], True)]
    selection = campaign.select(plan, pilots)
    tests = []
    if selection["skip"]:
        finding = {"verdict": selection["skip"]}
    else:
        for arm in plan["arms"]:
            tests += group(arm, [config(arm, selection["rates"][arm], seed) for seed in plan["confirmation_seeds"]],
                           False)
        finding = ({"verdict": "diverged"} if any(t.get("diverged") for t in tests)
                   else looplaw.outcome(question, tests, plan["confirmation_seeds"]))
    return {"round": number, "label": label, "precision": precision, "schedule": schedule, "pilots": pilots,
            "selection": selection, "tests": tests, "outcome": finding}


def wall_seconds(evidence: dict) -> float:
    return sum(r["wall_seconds"] for r in evidence["pilots"] + evidence["tests"])


def log2_optimum(outcome: dict) -> float | None:
    value = outcome.get("optimal_loops")
    return math.log2(value) if isinstance(value, (int, float)) and math.isfinite(value) and value > 0 else None


def contrast(reference: dict, replica: dict) -> dict:
    """How far a replica of one slice lands from its reference."""
    a, b = log2_optimum(reference["outcome"]), log2_optimum(replica["outcome"])
    expected = {(r["arm"], r["seed"]): r["test_loss"] for r in reference["tests"] if not r.get("diverged")}
    ratios = [math.log(max(r["test_loss"], 1e-12) / max(expected[r["arm"], r["seed"]], 1e-12))
              for r in replica["tests"] if not r.get("diverged") and (r["arm"], r["seed"]) in expected]
    rates = reference["selection"]["rates"]
    return {"round": replica["round"], "label": replica["label"],
            "reference_verdict": reference["outcome"]["verdict"], "replica_verdict": replica["outcome"]["verdict"],
            "reference_loops": reference["outcome"].get("optimal_loops"),
            "replica_loops": replica["outcome"].get("optimal_loops"),
            "shift": None if a is None or b is None else abs(a - b),
            "verdict_match": reference["outcome"]["verdict"] == replica["outcome"]["verdict"],
            "rate_matches": sum(rates[arm] == replica["selection"]["rates"].get(arm) for arm in rates),
            "arms": len(rates), "pairs": len(ratios),
            "mean_log_loss_ratio": statistics.mean(ratios) if ratios else None, "log_loss_ratios": ratios,
            "reference_wall_seconds": wall_seconds(reference), "replica_wall_seconds": wall_seconds(replica)}


def summarize(contrasts: list[dict]) -> dict:
    shifts = [math.inf if c["shift"] is None else c["shift"] for c in contrasts]
    ratios = [x for c in contrasts for x in c["log_loss_ratios"]]
    median = statistics.median(shifts)
    return {"slices": len(contrasts), "median_shift": median if math.isfinite(median) else None,
            "verdict_matches": sum(c["verdict_match"] for c in contrasts),
            "rate_matches": sum(c["rate_matches"] for c in contrasts), "arms": sum(c["arms"] for c in contrasts),
            "pairs": len(ratios), "mean_log_loss_ratio": statistics.mean(ratios) if ratios else None,
            "speedup": (sum(c["reference_wall_seconds"] for c in contrasts)
                        / sum(c["replica_wall_seconds"] for c in contrasts))}


def _value(summary: dict, key: str) -> float:
    return math.inf if summary[key] is None else summary[key]


def decide(summaries: dict[str, dict]) -> dict:
    """H23: fp32 stacking must reproduce the production slices; fp16 may add at most a small,
    pre-registered disagreement beyond fp32's. Adopt the fastest faithful mode, if fast enough."""
    fp32, fp16 = summaries.get("fp32"), summaries.get("fp16")
    h23a = (fp32 is not None and _value(fp32, "median_shift") <= MAX_SHIFT
            and abs(_value(fp32, "mean_log_loss_ratio")) <= MAX_BIAS)
    h23b = None if fp16 is None else bool(
        h23a and _value(fp16, "median_shift") <= _value(fp32, "median_shift") + FP16_SHIFT_MARGIN
        and fp16["verdict_matches"] >= fp32["verdict_matches"] - FP16_VERDICT_MARGIN
        and _value(fp16, "mean_log_loss_ratio") - _value(fp32, "mean_log_loss_ratio") <= FP16_BIAS_MARGIN)
    fast = {name: s["speedup"] >= MIN_SPEEDUP for name, s in summaries.items()}
    adopted = "fp16" if h23b and fast["fp16"] else "fp32" if h23a and fast["fp32"] else "production"
    return {"h23a_fp32_faithful": h23a, "h23b_fp16_faithful": h23b, "fast_enough": fast, "adopted": adopted,
            "wsd_precision": adopted if adopted != "production" else "fp32" if h23a else None}


def decide_wsd(summary: dict, floor: float | None) -> dict:
    """H24: WSD in place of cosine leaves the slice's answer within the replica noise floor.
    Without a measured floor the comparison is uninformative, so H24 is not supported."""
    shift, bias = _value(summary, "median_shift"), _value(summary, "mean_log_loss_ratio")
    return {"h24_wsd_equivalent": floor is not None and shift <= floor + WSD_SHIFT_MARGIN and bias <= WSD_LOSS_MARGIN,
            "noise_floor": floor}


def _num(value: float | None, digits: int = 2, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def report(plan: dict, source: dict, rows: list[dict], probe: dict, stage2: dict[str, list[dict]],
           summaries: dict, decision: dict, stage3: list[dict], wsd: dict | None) -> str:
    smoke = plan["smoke"]
    lines = [f"# {'SMOKE ONLY - ' if smoke else ''}Experiment 14: stacked training, speed and fidelity", "",
             f"Source `{source['git_commit']}`. Every stacked member keeps its own initial weights, batches, "
             "clipping, AdamW state and schedule, and writes the record the production trainer writes.", "",
             "## Stage 1: time per member update", "",
             "Geometric mean over lines and loop counts of production time per update divided by stacked time "
             "per member update (above 1 is faster). Wall time excludes setup and validation.", "",
             "| Members | " + " | ".join(plan["throughput"]["precisions"]) + " |",
             "| ---: |" + " ---: |" * len(plan["throughput"]["precisions"])]
    for count in plan["throughput"]["members"]:
        cells = []
        for precision in plan["throughput"]["precisions"]:
            values = [r["speedup"] for r in rows if r["mode"] == "stacked" and r["precision"] == precision
                      and r["members"] == count and r["speedup"]]
            missing = sum(1 for r in rows if r["mode"] == "stacked" and r["precision"] == precision
                          and r["members"] == count and not r["speedup"])
            text = _num(math.exp(statistics.mean(math.log(v) for v in values)), 2, "x") if values else "n/a"
            cells.append(text + (f" ({missing} failed)" if missing else ""))
        lines.append(f"| {count} | " + " | ".join(cells) + " |")
    drift = [r["ms_per_member_update"] for r in rows if r["mode"] == "production-repeat" and r["status"] == "ok"]
    first = [r["ms_per_member_update"] for r in rows if r["mode"] == "production" and r["status"] == "ok"]
    if drift and len(drift) == len(first):
        lines += ["", f"Production repeat / first: median {statistics.median(d / f for d, f in zip(drift, first)):.3f}."]
    lines += ["", "## Compile probe", ""]
    if probe["status"] == "ok":
        lines += ["| Line | Loops | Members | ms per member update | Setup s | Gain over uncompiled |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in probe["rows"]:
            base = [x["ms_per_member_update"] for x in rows if x["mode"] == "stacked" and x["status"] == "ok"
                    and (x["line"], x["loops"], x["precision"], x["members"])
                    == (r["line"], r["loops"], r["precision"], r["members"])]
            gain = base[0] / r["ms_per_member_update"] if base else None
            lines.append(f"| {r['line']} | {r['loops']} | {r['members']} | {r['ms_per_member_update']:.3f} | "
                         f"{_num(r['setup_seconds'], 1)} | {_num(gain, 2, 'x')} |")
    else:
        lines.append(f"torch.compile {probe['status']}{': ' + probe['reason'] if 'reason' in probe else ''}.")
    lines += ["", "## Stage 2: replaying H22 slices with stacked groups", "",
              "| Round | Mode | Reference | Replica | Shift (log2) | Rates kept | Log loss ratio | Speed |",
              "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: |"]

    def row(c: dict) -> str:
        return (f"| {c['round']} | {c['label']} | {c['reference_verdict']} {_num(c['reference_loops'])} | "
                f"{c['replica_verdict']} {_num(c['replica_loops'])} | {_num(c['shift'])} | "
                f"{c['rate_matches']}/{c['arms']} | {_num(c['mean_log_loss_ratio'], 3)} | "
                f"{c['reference_wall_seconds'] / c['replica_wall_seconds']:.2f}x |")

    lines += [row(c) for precision in plan["replica_precisions"] for c in stage2[precision]]
    lines += ["", "| Mode | Median shift | Verdicts kept | Mean log loss ratio | Speed |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for name, s in summaries.items():
        lines.append(f"| {name} | {_num(s['median_shift'])} | {s['verdict_matches']}/{s['slices']} | "
                     f"{_num(s['mean_log_loss_ratio'], 3)} | {s['speedup']:.2f}x |")
    h23b = decision["h23b_fp16_faithful"]
    lines += ["", f"H23a (fp32 stacking reproduces the production slices): "
                  f"{'supported' if decision['h23a_fp32_faithful'] else 'not supported'}.",
              "H23b (fp16 adds no more than the registered margins): "
              f"{'not run' if h23b is None else 'supported' if h23b else 'not supported'}.",
              f"Adopted trainer for the next registered study: **{decision['adopted']}**"
              f" (needs a faithful mode at least {MIN_SPEEDUP:g}x faster end to end).", ""]
    lines += ["## Stage 3: warmup-stable-decay schedule", ""]
    if wsd is None:
        lines.append("Not run: no faithful stacked mode to compare schedules with.")
    else:
        lines += ["| Round | Cosine | WSD | Shift (log2) | Rates kept | Log loss ratio |",
                  "| ---: | --- | --- | ---: | ---: | ---: |"]
        for c in stage3:
            lines.append(f"| {c['round']} | {c['reference_verdict']} {_num(c['reference_loops'])} | "
                         f"{c['replica_verdict']} {_num(c['replica_loops'])} | {_num(c['shift'])} | "
                         f"{c['rate_matches']}/{c['arms']} | {_num(c['mean_log_loss_ratio'], 3)} |")
        lines += ["", f"H24 (WSD keeps each slice's answer within the noise floor "
                      f"{_num(wsd['noise_floor'])} + {WSD_SHIFT_MARGIN:g} and loss within "
                      f"{WSD_LOSS_MARGIN:g}): {'supported' if wsd['h24_wsd_equivalent'] else 'not supported'}."]
    lines += ["", "Five slices at 0.1 PF on one GPU. A replica shares seeds with its reference, so disagreement "
              "measures the implementation, not seed noise. No historical result or default setting changed.", ""]
    return "\n".join(lines)


def evidence_hashes(results: Path) -> dict[str, str]:
    files = ["plan.json", "throughput.csv", "compile.json", "analysis.md"]
    files += sorted(p.relative_to(results).as_posix() for p in (results / "replicas").glob("*.json"))
    return {name: sha256(results / name) for name in files}


def run_study(root: Path, plan: dict, source: dict, device: torch.device, deadline: float, log: Log) -> Path:
    smoke = plan["smoke"]
    results = root / "results" / ("experiment-14-smoke" if smoke else "experiment-14")
    (results / "replicas").mkdir(parents=True, exist_ok=True)
    freeze(results / "plan.json", {"design": plan, "source": source})
    references = ([smoke_reference(root, source, device, deadline, log)] if smoke
                  else [load_reference(root, number) for number in plan["reference_rounds"]])
    rows = throughput(root, plan, source, device, deadline, log)
    write_rows(results / "throughput.csv", rows)
    probe = compile_probe(root, plan, source, device, deadline, log)
    freeze(results / "compile.json", probe)

    def replica(reference: dict, precision: str, schedule: str) -> dict:
        label = precision if schedule == "cosine" else f"{precision}-{schedule}"
        result = replicate(root, reference, precision, schedule, source, device, deadline, log)
        freeze(results / "replicas" / f"{label}-r{reference['round']:02}.json", result)
        return result

    cosine: dict[tuple[str, int], dict] = {}
    for index, reference in enumerate(references):
        order = plan["replica_precisions"][::1 if index % 2 == 0 else -1]
        for precision in order:
            cosine[precision, reference["round"]] = replica(reference, precision, "cosine")
    stage2 = {p: [contrast(r, cosine[p, r["round"]]) for r in references] for p in plan["replica_precisions"]}
    summaries = {p: summarize(stage2[p]) for p in plan["replica_precisions"]}
    decision = decide(summaries)
    precision = "fp32" if smoke else decision["wsd_precision"]
    stage3, wsd = [], None
    if precision is not None:
        stage3 = [contrast(cosine[precision, r["round"]], replica(r, precision, "wsd")) for r in references]
        wsd = decide_wsd(summarize(stage3), summaries[precision]["median_shift"])
    log(f"Decision: adopt {decision['adopted']}; WSD {'not run' if wsd is None else wsd['h24_wsd_equivalent']}")
    verify_source(source, device)
    analysis = report(plan, source, rows, probe, stage2, summaries, decision, stage3, wsd)
    (results / "analysis.md").write_text(analysis, encoding="utf-8")
    freeze(results / "complete.json", {"decision": decision, "summaries": summaries, "contrasts": stage2,
                                       "wsd": wsd, "wsd_summary": summarize(stage3) if stage3 else None,
                                       "wsd_contrasts": stage3, "sha256": evidence_hashes(results)})
    log(f"Done: {results.relative_to(root).as_posix()}/analysis.md")
    return results / "analysis.md"


def watch(root: Path, log: Log, *, between_rounds: bool = False) -> None:
    pin = environment(torch.device("cpu"))
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                     cwd=CODE_ROOT, text=True).strip()
    if not pin["git_commit"] or pin["git_dirty"] is not False or CODE_ROOT == root or branch != "HEAD":
        raise ValueError("Use a separate clean pinned code worktree and --root for the shared outputs")
    results = root / "results" / "experiment-14"
    if (results / "complete.json").exists():
        complete = json.loads((results / "complete.json").read_text(encoding="utf-8"))
        if complete["sha256"] != evidence_hashes(results):
            raise ValueError("Changed Experiment 14 results; do not repeat the study")
        log("Done: Experiment 14 already completed; no repeated work")
        return
    runs = root / "runs"

    def start() -> None:
        verify_source(pin, torch.device("cpu"))
        device = resolve_device("cuda")
        run_study(root, study_plan(), environment(device), device, time.monotonic() + STUDY_HOURS * 3600, log)

    if between_rounds:
        # The campaign checks study locks only before it starts a round, never between trials,
        # so the running round finishes undisturbed and the next one waits for these locks.
        with study_lock(runs / "exp14.lock"):
            log("Stage queue: holding exp14.lock so the loop-law campaign defers after its current round")
            factory.wait_until_ready(lambda: boundary_hold(root, "exp14.lock") or factory.published_hold()
                                     or factory.local_hold(root), time.monotonic() + BOUNDARY_HOURS * 3600,
                                     log, poll=30)
            with study_lock(runs / "research-factory.lock"):
                start()
        return
    # Hold no lock while waiting: the campaign defers to any study lock.
    factory.wait_until_ready(lambda: campaign_hold(root) or factory.published_hold() or factory.local_hold(root),
                             time.monotonic() + 36 * 3600, log)
    with study_lock(runs / "research-factory.lock"), study_lock(runs / "exp14.lock"):
        start()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--plan", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--watch", action="store_true")
    action.add_argument("--probe-compile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--between-rounds", action="store_true",
                        help="with --watch: run at the loop-law campaign's next round boundary")
    args = parser.parse_args()
    if args.between_rounds and not args.watch:
        parser.error("--between-rounds requires --watch")
    root = args.root.resolve()
    torch.set_num_threads(1)
    if args.plan:
        print(json.dumps(study_plan(), indent=2))
    elif args.smoke:
        with tempfile.TemporaryDirectory(prefix="loopbudget-exp14-") as directory:
            device = torch.device("cpu")
            path = run_study(Path(directory), study_plan(True), environment(device), device,
                             time.monotonic() + 1800, print)
            print(path.read_text(encoding="utf-8"))
    elif args.probe_compile:
        rows = probe_compile(study_plan(), print)
        print("PROBE " + json.dumps(rows), flush=True)
    elif args.watch:
        log = timestamped_log(root / "runs" / "exp14-pipeline.log")
        try:
            watch(root, log, between_rounds=args.between_rounds)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            log(f"Stopped: {error}")
            raise
    else:
        print(json.dumps({"factory_hold": factory.published_hold(), "local_hold": factory.local_hold(root),
                          "study_hold": campaign_hold(root),
                          "completed": (root / "results" / "experiment-14" / "complete.json").exists()}))


if __name__ == "__main__":
    main()
