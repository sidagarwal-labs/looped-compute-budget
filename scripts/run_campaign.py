"""Factory order 177: evidence-driven, time-limited architecture comparisons.

Read-only by default. --watch is the single CPU supervisor; a short-lived child
owns each GPU comparison. --audit replays verified records without training.
--watch-readme follows published comparisons without controlling the study.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget import campaign, compute95, coverage, factory, frontier, looplaw, transferlaw  # noqa: E402
from loopbudget.train import TrainConfig, environment, resolve_device, run_name, timestamped_log  # noqa: E402
import factory_review  # noqa: E402
from run_experiment_6 import interval  # noqa: E402
from run_experiment_10 import compare, freeze, read_record, study_lock, verify_source  # noqa: E402
from run_experiment_11 import sha256  # noqa: E402
from run_experiment_12 import run_config  # noqa: E402
import run_experiment_13 as efficiency  # noqa: E402


EFFICIENCY_PIN = "c953291bdf796a090c70e53704419b7ae5d171d2"
ORIGINAL_CONTROLLER = "78e92143e7639870e0ec9bab2b95b1d82a367316"
CONTINUOUS_CONTROLLER = "5f0e9561ecf88ddd086cf27411e8f2ffc7d76b8e"
REVIEWED_SHA256 = "57aafd01048c5786199ee92726085c6e8489f9a340a680f3d7e29ea37debb4d3"
FACTORY_CONTROLLER = "7aca80609b08b25338eeab50fde4e4c2340b8ecc"
RECOVERED_ROUND = 34
RECOVERY_SHA256 = "8ef3bb363ed9ce786082e6827cd3c6d2ab64d4643d4b400eda0a34380b00c340"
RECOVERED_SHA256 = "f2c3c76b09010dc647acf04ba161df7644c186e4a82be38cb5f09ef725b68bd4"
WINDOW_CONTROLLER = "3118c9fbc1ec0129adb7cad506a5e01330e27bb3"
FINAL_SHA256 = "cd61a6cf0f23fd59d4ee74fba57031b2ffea0cf0ec766b2e41e0f84f09281876"
SCALE_CONTROLLER = "94037f2e549b7a686ad789341f002773b7aef442"
PLACEMENT_PLAN_SHA256 = "48c393c5faa9b8117f86d35c2e19b1930cee1962185424371226d777f423de32"
C95_CONTROLLER = "eedb3ce6dd25fb655290202e98562cf1d81d94d5"
COST_STOP_SHA256 = "8260ceb48f9a5441e01f43686079ee3880bdffb3da0a987027f5ee9820953885"
COVERAGE_CONTROLLER = "4a26fc10bdeed7809816a10809cfccd02ee6ad2f"
LIMIT_STOP_SHA256 = "3cd1f5a6df0b737a2dd364bd655e9a99dfd3d0d1c7c9395f92094e08986a7fc7"
LAW_CONTROLLER = "6ca2cc3fd3850c4022182d2735c20c80dc154ad4"
LAW_STOP_SHA256 = "44fc6441b5d74bd136852fe2747c9e9d9172d451b9a89204b79957be1447421f"
RECHECK_SECONDS = 30
H19_AFTER = 41
H19_DIGITS = (12, 16)


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def transfer_receipt(revision: str) -> dict:
    if not re.fullmatch("[0-9a-f]{40}", revision) or revision == LAW_CONTROLLER:
        raise ValueError("Expected a new loop-transfer revision")
    return {"policy": transferlaw.POLICY, "order": factory.ORDER["ticket"], "after_round": transferlaw.AFTER,
            "parent_sha256": LAW_STOP_SHA256, "previous_revision": LAW_CONTROLLER, "controller_revision": revision,
            "max_starts": looplaw.MAX_STARTS, "end": looplaw.END.isoformat(),
            "questions": [transferlaw.question(i) for i in range(len(transferlaw.LADDER))]}


def continuation(root: Path) -> dict | None:
    """Validate each prospective change against its own historical boundary."""
    folder = root / "results" / "campaign"
    path = folder / "cadence.json"
    agenda = folder / "factory.json"
    timing = folder / "timing.json"
    scale = folder / "scale.json"
    target = folder / "c95.json"
    transfer = folder / "coverage.json"
    law = folder / "looplaw.json"
    followup = folder / "transferlaw.json"
    if followup.exists() and not law.exists():
        raise ValueError("Missing loop-law policy for the transfer tests")
    if law.exists() and not transfer.exists():
        raise ValueError("Missing coverage policy for the loop-law handoff")
    if transfer.exists() and not target.exists():
        raise ValueError("Missing C95 policy for the coverage handoff")
    if target.exists() and not scale.exists():
        raise ValueError("Missing scale policy for the C95 handoff")
    if scale.exists() and not timing.exists():
        raise ValueError("Missing timing policy for the scale handoff")
    if timing.exists() and not agenda.exists():
        raise ValueError("Missing factory policy for the timing handoff")
    if not path.exists():
        if agenda.exists():
            raise ValueError("Missing cadence receipt for the factory handoff")
        return None
    change = read(path)
    after = change["after_round"]
    if (set(change) != {"cadence", "after_round", "previous_revision", "controller_revision", "parent_sha256"}
            or change["cadence"] != "continuous"
            or type(after) is not int or not 1 <= after < campaign.MAX_ROUNDS
            or change["previous_revision"] != ORIGINAL_CONTROLLER
            or not re.fullmatch("[0-9a-f]{40}", change["controller_revision"])
            or change["controller_revision"] == ORIGINAL_CONTROLLER
            or sha256(folder / f"round-{after:02}" / "complete.json") != change["parent_sha256"]):
        raise ValueError("Invalid campaign cadence handoff")
    if agenda.exists():
        receipt = read(agenda)
        revision = receipt["controller_revision"]
        parent = folder / f"round-{campaign.REVIEWED_ROUNDS:02}" / "complete.json"
        if (after != 2 or change["controller_revision"] != CONTINUOUS_CONTROLLER
                or not re.fullmatch("[0-9a-f]{40}", revision)
                or revision in (ORIGINAL_CONTROLLER, CONTINUOUS_CONTROLLER)
                or receipt != {"policy": "rate-controls-v1", "order": factory.ORDER["ticket"],
                               "after_round": campaign.REVIEWED_ROUNDS, "parent_sha256": REVIEWED_SHA256,
                               "previous_revision": CONTINUOUS_CONTROLLER, "controller_revision": revision}
                or sha256(parent) != REVIEWED_SHA256 or read(parent)["next"] is not None):
            raise ValueError("Invalid factory handoff after the reviewed stop")
        change["factory_revision"] = revision
    if timing.exists():
        receipt = read(timing)
        revision = receipt["controller_revision"]
        recovered = folder / f"round-{RECOVERED_ROUND:02}"
        if (change["factory_revision"] != FACTORY_CONTROLLER
                or not re.fullmatch("[0-9a-f]{40}", revision)
                or revision in (ORIGINAL_CONTROLLER, CONTINUOUS_CONTROLLER, FACTORY_CONTROLLER)
                or sha256(recovered / "recovery.json") != RECOVERY_SHA256
                or sha256(recovered / "complete.json") != RECOVERED_SHA256
                or receipt != {"policy": "reserved-windows-v1", "order": factory.ORDER["ticket"],
                               "after_round": RECOVERED_ROUND, "recovery_sha256": RECOVERY_SHA256,
                               "parent_sha256": RECOVERED_SHA256,
                               "previous_revision": FACTORY_CONTROLLER, "controller_revision": revision}):
            raise ValueError("Invalid timing handoff after recovery")
        change["timing_revision"] = revision
    if scale.exists():
        receipt = read(scale)
        revision = receipt["controller_revision"]
        final = folder / f"round-{frontier.AFTER:02}" / "complete.json"
        if (change["timing_revision"] != WINDOW_CONTROLLER
                or not re.fullmatch("[0-9a-f]{40}", revision)
                or revision in (ORIGINAL_CONTROLLER, CONTINUOUS_CONTROLLER, FACTORY_CONTROLLER, WINDOW_CONTROLLER)
                or sha256(final) != FINAL_SHA256 or read(final)["next"] is not None
                or receipt != {"policy": frontier.POLICY, "order": factory.ORDER["ticket"],
                               "after_round": frontier.AFTER, "parent_sha256": FINAL_SHA256,
                               "previous_revision": WINDOW_CONTROLLER, "controller_revision": revision,
                               "max_starts": campaign.MAX_ROUNDS, "end": campaign.END.isoformat()}):
            raise ValueError("Invalid scale handoff after the closed campaign")
        change["scale_revision"] = revision
    if target.exists():
        receipt = read(target)
        revision = receipt["controller_revision"]
        previous = folder / f"round-{frontier.C95_AFTER:02}"
        completed = previous / "complete.json"
        if (change["scale_revision"] != SCALE_CONTROLLER or not re.fullmatch("[0-9a-f]{40}", revision)
                or revision == SCALE_CONTROLLER or sha256(previous / "plan.json") != PLACEMENT_PLAN_SHA256
                or read(completed)["next"] is None
                or receipt != {"policy": frontier.C95_POLICY, "order": factory.ORDER["ticket"],
                               "after_round": frontier.C95_AFTER, "parent_sha256": sha256(completed),
                               "previous_revision": SCALE_CONTROLLER, "controller_revision": revision,
                               "max_starts": campaign.MAX_ROUNDS, "end": campaign.END.isoformat()}):
            raise ValueError("Invalid C95 handoff after the placement comparison")
        change["c95_revision"] = revision
    if transfer.exists():
        receipt = read(transfer)
        revision = receipt["controller_revision"]
        stop = folder / f"round-{coverage.AFTER:02}" / "complete.json"
        if (change["c95_revision"] != C95_CONTROLLER or not re.fullmatch("[0-9a-f]{40}", revision)
                or revision in change.values() or sha256(stop) != COST_STOP_SHA256 or read(stop)["next"] is not None
                or receipt != {"policy": coverage.POLICY, "order": factory.ORDER["ticket"],
                               "after_round": coverage.AFTER, "parent_sha256": COST_STOP_SHA256,
                               "previous_revision": C95_CONTROLLER, "controller_revision": revision,
                               "max_starts": campaign.MAX_ROUNDS, "end": campaign.END.isoformat()}):
            raise ValueError("Invalid coverage handoff after the reviewed cost stop")
        change["coverage_revision"] = revision
    if law.exists():
        receipt = read(law)
        revision = receipt["controller_revision"]
        stop = folder / f"round-{looplaw.AFTER:02}" / "complete.json"
        if (change["coverage_revision"] != COVERAGE_CONTROLLER or not re.fullmatch("[0-9a-f]{40}", revision)
                or revision in change.values() or sha256(stop) != LIMIT_STOP_SHA256 or read(stop)["next"] is not None
                or receipt != {"policy": looplaw.POLICY, "order": factory.ORDER["ticket"],
                               "after_round": looplaw.AFTER, "parent_sha256": LIMIT_STOP_SHA256,
                               "previous_revision": COVERAGE_CONTROLLER, "controller_revision": revision,
                               "max_starts": looplaw.MAX_STARTS, "end": looplaw.END.isoformat()}):
            raise ValueError("Invalid loop-law handoff after the start limit")
        change["law_revision"] = revision
    if followup.exists():
        receipt = read(followup)
        revision = receipt["controller_revision"]
        stop = folder / f"round-{transferlaw.AFTER:02}" / "complete.json"
        if (change["law_revision"] != LAW_CONTROLLER or revision in change.values()
                or sha256(stop) != LAW_STOP_SHA256 or read(stop)["next"] is not None
                or receipt != transfer_receipt(revision)):
            raise ValueError("Invalid loop-transfer handoff after the reviewed H22 stop")
        change["followup_revision"] = revision
    return change


def controller(change: dict) -> str:
    return (change.get("followup_revision") or change.get("law_revision")
            or change.get("coverage_revision") or change.get("c95_revision")
            or change.get("scale_revision") or change.get("timing_revision")
            or change.get("factory_revision") or change["controller_revision"])


def trial_directory(root: Path, group: str, plan: dict, config: TrainConfig, pilot: bool) -> Path:
    group += "-smoke" if plan["smoke"] else ""
    return root / "runs" / (group + ("-pilot" if pilot else "")) / run_name(config)


def recorded(root: Path, group: str, plan: dict, config: TrainConfig, source: dict, pilot: bool) -> dict:
    run = trial_directory(root, group, plan, config, pilot)
    record = read_record(run, config, source)
    if record["failed"] and pilot and plan.get("diverged_pilots") == "exclude":
        return efficiency.diverged_row(run, config, record)
    if record["failed"] or (pilot and any(run.glob("eval-test*.json"))):
        raise ValueError(f"Divergence or test-scored pilot: {run.name}")
    return efficiency.measured_row(run, plan, config, record, pilot=pilot)


def verify_handoff(root: Path) -> dict:
    prior = efficiency.verify_previous(root)
    results = root / "results" / "experiment-13"
    frozen = read(results / "plan.json")
    source, plan = frozen["source"], frozen["design"]
    if (source["git_commit"] != EFFICIENCY_PIN or source["git_dirty"] is not False
            or plan != efficiency.study_plan() or frozen["previous"] != prior):
        raise ValueError("Unregistered or mismatched Experiment 13 handoff")
    complete = read(results / "complete.json")
    if complete["sha256"] != efficiency.evidence_hashes(results, complete["result"] is not None):
        raise ValueError("Experiment 13 report digests do not match")

    configs = {c["batch_size"]: c for c in plan["configs"]}
    baseline = incumbent = min(configs)
    pilots, decisions, misses = [], [], 0

    def row(batch: int, seed: int, pilot: bool) -> dict:
        config = run_config({"config": configs[batch]}, configs[batch]["lr"], seed)
        return recorded(root, "exp13", plan, config, source, pilot)

    def check_csv(name: str, rows: list[dict]) -> None:
        with (results / name).open(encoding="utf-8", newline="") as f:
            expected = [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
            if list(csv.DictReader(f)) != expected:
                raise ValueError(f"Experiment 13 {name} does not reproduce")

    for batch in configs:
        pair = [row(batch, s, True) for s in plan["pilot_seeds"]]
        pilots.extend(pair)
        decision = efficiency.pilot_decision(pilots, incumbent, misses)
        if read(results / f"pilot-{batch}.json") != {"rows": pair, "decision": decision}:
            raise ValueError("Experiment 13 pilot decision does not reproduce")
        decisions.append(decision)
        incumbent, misses = decision["incumbent"], decision["consecutive_misses"]
        if decision["stop"]:
            break
    check_csv("pilots.csv", pilots)
    reason = decisions[-1]["stop"] or "registered batch ceiling"
    if read(results / "selection.json") != {"batch": incumbent, "stop": reason, "decisions": decisions}:
        raise ValueError("Experiment 13 batch selection does not reproduce")
    result = None
    if incumbent != baseline:
        confirmations = [row(b, s, False) for i, s in enumerate(plan["confirmation_seeds"])
                         for b in ((baseline, incumbent) if i % 2 == 0 else (incumbent, baseline))]
        check_csv("test.csv", confirmations)
        result = efficiency.compare(confirmations, plan["confirmation_seeds"])
    if complete["result"] != result:
        raise ValueError("Experiment 13 paired decision does not reproduce")
    if result is None and (results / "test.csv").exists():
        raise ValueError("Unselected batch has test evidence")

    with (root / "results" / "experiment-12" / "test.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    arms = [[r for r in rows if r["cell"] == f"high-loops-{n}"] for n in (2, 4)]
    reference, candidate = [{int(r["seed"]): float(r["hard_accuracy"]) for r in arm} for arm in arms]
    contrast = compare(candidate, reference)
    verdict = direction(contrast)
    if any(sum(float(r["validation_c0"]) >= 90 for r in arm) < 4 for arm in arms):
        verdict = "learning-limited"
    return {"experiment_12": prior, "experiment_13_sha256": sha256(results / "complete.json"),
            "loop_verdict": verdict, "four_minus_two_points": contrast["mean"],
            "batch": incumbent if result and result["supported"] else baseline}


def direction(contrast: dict) -> str:
    return {"supported": "candidate", "baseline better": "reference",
            "not supported": "inconclusive"}[contrast["verdict"]]


def outcome(question: dict, rows: list[dict], seeds: list[int]) -> dict:
    if question.get("grid") == "loop-law":
        return looplaw.outcome(question, rows, seeds)
    if question.get("grid") == "coverage":
        result = coverage.outcome(question, rows, seeds)
        result["interval"] = list(interval(result["paired_gaps"]))
        return result
    arms = [{r["seed"]: r for r in rows if r["arm"] == arm} for arm in ("reference", "candidate")]
    if len(rows) != 2 * len(seeds) or any(sorted(arm) != seeds for arm in arms):
        raise ValueError("Missing or duplicate confirmation seeds")
    base, alternative = arms
    contrast = compare({s: alternative[s]["test_hard"] for s in seeds},
                       {s: base[s]["test_hard"] for s in seeds})
    verdict = direction(contrast)
    if question["axis"] == "transfer":
        verdict = "candidate" if efficiency.compare(rows, seeds)["supported"] else "inconclusive"
    learned = [sum(r["validation_c0"] >= 90 for r in arm.values()) for arm in arms]
    loss_stats = {}
    scale = question.get("grid") == "scale"
    if scale:
        losses = [alternative[s]["test_loss"] - base[s]["test_loss"] for s in seeds]
        gap = statistics.mean(losses)
        margin = 0.05 * max(statistics.mean(r["test_loss"] for r in arm.values()) for arm in arms)
        wins = sum(x < 0 for x in losses)
        verdict = "inconclusive"
        if gap <= -margin and wins >= 4:
            verdict = "candidate"
        elif gap >= margin and sum(x > 0 for x in losses) >= 4:
            verdict = "reference"
        loss_stats = {"loss_gap": gap, "loss_interval": list(interval(losses)), "lower_loss_pairs": wins}
    saturated = (all(sum(r["test_hard"] >= 95 for r in arm.values()) >= 4 for arm in arms)
                 if scale else all(r["test_hard"] >= 99 for r in rows))
    if question["axis"] in frontier.C95_PAIRS:
        timing = compute95.compare(question["digits"], arms, seeds)
        loss_stats["c95"] = timing
        verdict = next((name for name in campaign.DECISIVE if timing[name] >= 4), "inconclusive")
        saturated = False  # Endpoint ties are exactly where the time-to-target comparison matters.
    if min(learned) < 4:
        verdict = "learning-limited"
    elif saturated:
        verdict = "ceiling"
    return {"verdict": verdict, **loss_stats, "gap": contrast["mean"], "interval": list(interval(contrast["gaps"])),
            "positive_pairs": contrast["positive"], "learned": learned,
            "median_speedup": statistics.median(base[s]["wall_seconds"] / alternative[s]["wall_seconds"]
                                                for s in seeds),
            "means": [{key: statistics.mean(r[key] for r in arm.values())
                       for key in ("test_hard", "test_loss", "wall_seconds")} for arm in arms]}


def window_receipt(folder: Path, registration: dict, rows: list[dict], trial: str, reserve: int) -> dict:
    """A second admission can spend only the unused job time, never a new job budget."""
    _, window, most = campaign.limits(registration["design"].get("policy") == looplaw.POLICY)
    unused = math.floor(window.total_seconds() - sum(r["wall_seconds"] for r in rows))
    if registration["start"] >= most or unused <= reserve:
        raise ValueError("No remaining admission or job time for a safe continuation")
    prefix = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    design = registration["design"]
    pilots = len(design["pilot_seeds"]) * sum(len(a["rates"]) for a in design["arms"].values())
    return {"start": registration["start"] + 1, "plan_sha256": sha256(folder / "plan.json"),
            "selection_sha256": sha256(folder / "selection.json") if len(rows) >= pilots else None,
            "completed": len(rows), "prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest(),
            "next_trial": trial, "reserve_seconds": reserve, "remaining_seconds": unused}


def compare_round(root: Path, folder: Path, registration: dict, device: torch.device | None,
                  deadline: float, log: efficiency.Log) -> dict:
    """With no device, verify each original record instead of running anything."""
    plan, source = registration["design"], registration["source"]
    number = registration["round"]
    timed = "start" in registration
    pending, used = campaign.window_files(root, number)
    boundary = None
    if timed and used.exists():
        boundary = read(used)
        if not isinstance(boundary, dict):
            raise ValueError("Invalid continuation receipt")
    count = boundary["completed"] if boundary is not None else 0
    if type(count) is not int or count < 0:
        raise ValueError("Invalid continuation trial count")
    rows: list[dict] = []
    retained: set[Path] = set()

    def trial(arm: str, rate: float, seed: int, pilot: bool) -> dict:
        nonlocal deadline
        config = run_config(plan["arms"][arm], rate, seed)
        group = f"campaign-{number:02}-{arm}"
        reserve = campaign.trial_reserve(arm, plan["arms"][arm]["flops"], rows) if timed else 0
        name = run_name(config)
        if boundary is not None and len(rows) == count:
            if boundary != window_receipt(folder, registration, rows, name, reserve):
                raise ValueError("Changed continuation evidence or next trial")
            if device is not None:
                if pilot and (folder / "selection.json").exists():
                    raise ValueError("Unexpected rate selection before the pilots completed")
                if set((root / "runs").glob(f"campaign-{number:02}-*/*")) != retained:
                    raise ValueError("Unexpected partial or extra trial at continuation")
                deadline -= (campaign.limits(plan.get("policy") == looplaw.POLICY)[1].total_seconds()
                             - boundary["remaining_seconds"])
                log(f"Stage research: verified {count} trials; continuing at {name}")
        if device is None or len(rows) < count:
            result = recorded(root, group, plan, config, source, pilot)
            if device is not None:
                retained.add(trial_directory(root, group, plan, config, pilot))
        else:
            try:
                result = efficiency.measure(root, plan, config, source, device, deadline, log,
                                            pilot=pilot, group=group, reserve=reserve)
            except factory.AdmissionTimeout:
                if not timed or boundary is not None:
                    raise
                receipt = window_receipt(folder, registration, rows, name, reserve)
                freeze(pending, receipt)
                log(f"Waiting: deferred before {name}; need {reserve}s, "
                    f"{max(0, int(deadline - time.monotonic()))}s left. Rechecking a new admission.")
                raise
        row = {"arm": arm, "lr": rate, **result}
        rows.append(row)
        return row

    pilots = [trial(arm, rate, seed, True) for seed in plan["pilot_seeds"]
              for arm, settings in plan["arms"].items() for rate in settings["rates"]]
    selection = campaign.select(plan, pilots)
    path = folder / "selection.json"
    evidence = {"pilots": pilots, "selection": selection}
    if device is None or count >= len(pilots):
        if read(path) != evidence:
            raise ValueError("Changed pilot evidence or rate selection")
    else:
        freeze(path, evidence)
    tests = []
    if selection["skip"]:
        finding = {"verdict": selection["skip"]}
    else:
        for i, seed in enumerate(plan["confirmation_seeds"]):
            arms = list(plan["arms"])
            offset = i % len(arms)
            for arm in arms[offset:] + arms[:offset]:
                tests.append(trial(arm, selection["rates"][arm], seed, False))
        finding = outcome(registration["question"], tests, plan["confirmation_seeds"])
    if boundary is not None and count >= len(rows):
        raise ValueError("Continuation points past the last registered trial")
    return {"plan_sha256": sha256(folder / "plan.json"), "selection_sha256": sha256(path),
            **({"continuation": boundary} if boundary is not None else {}),
            "tests": tests, "outcome": finding}


def register(origin: dict, history: list[dict], source: dict, slot: datetime, parent: str | None,
             *, smoke: bool = False, continuous: bool = False, agenda: bool = False,
             timed: bool = False, scale: bool = False, c95: bool = False, transfer: bool = False,
             law: bool = False, followup: bool = False) -> dict:
    question, reason = campaign.next_question(origin, history, agenda=agenda, scale=scale, c95=c95,
                                              transfer=transfer, law=law, followup=followup)
    if question is None:
        raise ValueError(reason)
    number = len(history) + 1
    # Freeze a prediction before looking at the new validation runs.
    current = history[looplaw.AFTER:] if law else history[frontier.AFTER:] if scale else history
    prior = [r["outcome"]["verdict"] for r in current
             if r["question"]["axis"] == question["axis"] and r["outcome"]["verdict"] in campaign.DECISIVE]
    prediction = prior[-1] if prior else origin["loop_verdict"] if question["axis"] == "loops" else None
    if scale and not prior and question["axis"] != "edges":
        prediction = "candidate"
    if question["axis"] in frontier.C95_PAIRS:
        prediction = "candidate" if question["axis"] == "c95-deep" else None
    if transfer:
        prediction = "candidate" if question.get("percent") == 0 else None
    if law:
        prediction = None  # Quantitative forecasts live in the question itself.
    policy = looplaw.POLICY if law else coverage.POLICY if transfer else frontier.C95_POLICY
    return {"round": number, "slot": slot.isoformat(), "parent_sha256": parent,
            **({"policy": policy} if c95 else {}),
            **({"cadence": "continuous"} if continuous else {}),
            **({"start": campaign.starts(current) + 1} if timed else {}),
            "origin": origin, "source": source, "question": question, "why": reason,
            "prediction": prediction if prediction in campaign.DECISIVE else None,
            "design": campaign.design(question, number, smoke=smoke)}


def summary(plan: dict, result: dict) -> dict:
    def label(arm: dict) -> str:
        c = arm["config"]
        if "block_order" in arm:
            layout = c.get("placement", "whole")
            sequence = "".join(chr(65 + k) for k in arm["block_order"])
            data = (f"pool of {c['train_pool_size']:,}" if c["train_pool_size"] else
                    "25% hard mix" if c.get("hard_mix") else "online uniform")
            if "hard_percent" in c:
                data = f"{c['hard_percent']}% targeted"
            if c["answer_format"] in ("pointer", "trace"):
                data = "written path" if c["answer_format"] == "trace" else "direct endpoint"
            return (f"{layout} `{sequence}`, width {c['width']}, {arm['parameters']:,} parameters, "
                    f"{arm['steps']:,} updates, {arm['draws']:,} draws ({data}), {arm['flops'] / 1e15:.3f} PFLOPs")
        return (f"{arm['parameters']:,} parameters, width {c['width']}, {c['blocks']} blocks x "
                f"{c['loops']} loops, {arm['steps']:,} updates at batch {c['batch_size']}")

    return {"round": plan["round"], "slot": plan["slot"], "question": plan["question"],
            "continuous": plan.get("cadence") == "continuous",
            **({"extra_starts": 1} if "continuation" in result else {}),
            "why": plan["why"], "prediction": plan["prediction"], "outcome": result["outcome"],
            "arms": {k: label(v) for k, v in plan["design"]["arms"].items()}}


def replay(root: Path, origin: dict, *, smoke: bool = False,
           allow_deferred: bool = False) -> tuple[list[dict], str | None]:
    history, parent = [], None
    source = None
    change = continuation(root)
    folders = campaign.round_folders(root / "results" / "campaign")
    for folder in folders:
        timed = bool(change and "timing_revision" in change and len(history) >= RECOVERED_ROUND)
        scale = bool(change and "scale_revision" in change and len(history) >= frontier.AFTER)
        c95 = bool(change and "c95_revision" in change and len(history) >= frontier.C95_AFTER)
        transfer = bool(change and "coverage_revision" in change and len(history) >= coverage.AFTER)
        law = bool(change and "law_revision" in change and len(history) >= looplaw.AFTER)
        followup = bool(change and "followup_revision" in change and len(history) >= transferlaw.AFTER)
        complete = (folder / "complete.json").is_file()
        if folder.name != f"round-{len(history) + 1:02}" or (
                not complete and not (allow_deferred and timed and folder == folders[-1])):
            raise ValueError(f"Missing or partial round at {folder.name}; inspect, never auto-retry")
        plan = read(folder / "plan.json")
        if source is None:
            source = plan["source"]
            if change and source["git_commit"] != change["previous_revision"]:
                raise ValueError("Unexpected original campaign revision")
        continuous = bool(change and len(history) >= change["after_round"])
        if change and len(history) == change["after_round"]:
            source = {**source, "git_commit": change["controller_revision"]}
        agenda = bool(change and "factory_revision" in change and len(history) >= campaign.REVIEWED_ROUNDS)
        if agenda and len(history) == campaign.REVIEWED_ROUNDS:
            source = {**source, "git_commit": change["factory_revision"]}
        if timed and len(history) == RECOVERED_ROUND:
            source = {**source, "git_commit": change["timing_revision"]}
        if scale and len(history) == frontier.AFTER:
            source = {**source, "git_commit": change["scale_revision"]}
        if c95 and len(history) == frontier.C95_AFTER:
            source = {**source, "git_commit": change["c95_revision"]}
        if transfer and len(history) == coverage.AFTER:
            source = {**source, "git_commit": change["coverage_revision"]}
        if law and len(history) == looplaw.AFTER:
            source = {**source, "git_commit": change["law_revision"]}
        if followup and len(history) == transferlaw.AFTER:
            source = {**source, "git_commit": change["followup_revision"]}
        if not smoke and (not source["git_commit"] or source["git_dirty"] is not False or source["device"] != "cuda"):
            raise ValueError("Unregistered campaign source")
        slot = datetime.fromisoformat(plan["slot"])
        window = campaign.slot(slot, law=law)
        if (window is None or (not continuous and window != slot)
                or (history and slot <= datetime.fromisoformat(history[-1]["slot"]))
                or plan != register(origin, history, source, slot, parent, smoke=smoke,
                                    continuous=continuous, agenda=agenda, timed=timed, scale=scale, c95=c95,
                                    transfer=transfer, law=law, followup=followup)):
            raise ValueError("Campaign order, predecessor or question changed")
        if not complete:
            require_deferred(root, folder, change)
            break
        result = compare_round(root, folder, plan, None, 0, print)
        history.append(summary(plan, result))
        if change and "timing_revision" in change and len(history) == RECOVERED_ROUND:
            history[-1]["extra_starts"] = 1
        question, lesson = campaign.next_question(origin, history, agenda=agenda, scale=scale, c95=c95,
                                                  transfer=transfer, law=law, followup=followup)
        if read(folder / "complete.json") != {**result, "next": question, "lesson": lesson}:
            raise ValueError("Campaign evidence or conclusions do not reproduce")
        parent = sha256(folder / "complete.json")
    return history, parent


def panel_contrasts(folder: Path, first: int, tests: list[dict]) -> list[str]:
    """Secondary comparisons only, never used to select a rate or the next study."""
    primary = read(folder / f"round-{first:02}" / "complete.json")["tests"]
    if not primary or not tests:
        return ["No full four-layout panel: at least one comparison stopped at validation.", ""]
    middle = {t["seed"]: t["test_loss"] for t in primary if t["arm"] == "candidate"}
    lines = [f"Exploratory paired loss differences vs. Round {first} (same seeds and test sample):"]
    for arm, label in (("reference", "whole"), ("candidate", "early")):
        other = {t["seed"]: t["test_loss"] for t in tests if t["arm"] == arm}
        if middle.keys() != other.keys():
            raise ValueError("Mismatched placement panel seeds")
        gaps = [middle[s] - other[s] for s in middle]
        low, high = interval(gaps)
        lines.append(f"- Middle minus {label}: {statistics.mean(gaps):+.4f} [{low:+.4f}, {high:+.4f}].")
    return [*lines, ""]


def coverage_report(folder: Path, history: list[dict]) -> list[str]:
    recent = history[coverage.AFTER:]
    lines = ["# Coverage, traversal and parameter transfer", "",
             "[Protocol](../../docs/coverage-transfer.md) / [Registration](coverage.json) / "
             "[Previous rounds](scale.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)",
             "", f"{campaign.starts(history[frontier.AFTER:])} of {campaign.MAX_ROUNDS} starts used, "
             "including the previous phase and continuations. Results below are from independently replayed jobs.",
             "", "## Does coverage change the value of looping?", "", *coverage.forecast(recent), ""]
    for entry in recent:
        n, q, result = entry["round"], entry["question"], entry["outcome"]
        label = f"round-{n:02}"
        plan = read(folder / label / "plan.json")["design"]
        done = read(folder / label / "complete.json")
        pilots = read(folder / label / "selection.json")["pilots"]
        tests = done["tests"]
        walk = q["axis"] == "pointer"
        names = ("Eight untied", "Looped", "Written") if walk else ("Three passes", "Five passes", "One pass")
        lines += [f"## Round {n}: {coverage.title(q)}", "",
                  f"Fixed learning rate {pilots[0]['lr']:g}. "
                  f"Total training {sum(t['train_seconds'] for t in pilots + tests)/3600:.3f} h; "
                  f"job time {sum(t['wall_seconds'] for t in pilots + tests)/3600:.3f} h, excluding test scoring.",
                  ""]
        for key, name in zip(coverage.ARMS, names, strict=True):
            lines.append(f"- {name}: {entry['arms'][key]}.")
        if "continuation" in done:
            lines += ["", f"Continued after {done['continuation']['completed']} verified jobs."]
        if tests:
            lines += ["", "| Model | Hard test accuracy | Token loss | Learned | Mean wall s |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            for name, stats, learned in zip(names, result["means"], result["learned"], strict=True):
                lines.append(f"| {name} | {stats['test_hard']:.2f}% | {stats['test_loss']:.6f} | "
                             f"{learned}/5 | {stats['wall_seconds']:.1f} |")
            if walk:
                lines += ["", "Accuracy scores the generated endpoint. Written and direct token losses "
                          "condition on different prefixes and are not compared."]
            low, high = result["interval"]
            metric = "Looped minus untied accuracy (points)" if walk else "Three minus five loss (nats/token)"
            verdict = {"reference": names[0] + " favored", "candidate": names[1] + " favored"}.get(
                result["verdict"], result["verdict"])
            lines += ["", f"**{verdict}.** {metric}: {statistics.mean(result['paired_gaps']):+.5f}; "
                      f"unadjusted paired 95% interval [{low:+.5f}, {high:+.5f}].",
                      "", *coverage.measurements(plan, tests), ""]
        else:
            lines += ["", f"**{result['verdict']}**. Validation pilots only; no held-out claim.", ""]
        lines += [f"[Plan]({label}/plan.json) / [Pilots]({label}/selection.json) / "
                  f"[Per-seed evidence]({label}/complete.json)", ""]
    final = read(folder / f"round-{recent[-1]['round']:02}" / "complete.json")
    return lines + ["## Next decision", "", final["lesson"], ""]


def law_report(folder: Path, history: list[dict]) -> list[str]:
    followup = history[-1]["question"].get("study") == transferlaw.POLICY
    recent = history[transferlaw.AFTER if followup else looplaw.AFTER:]
    heading, page, receipt, previous = (
        ("Loop transfer (H26/H27)", "transfer-law", "transferlaw", "loop-law") if followup else
        ("Loop-law study (H22)", "loop-law", "looplaw", "coverage"))
    decisions = transferlaw.forecast(recent) if followup else looplaw.forecast(recent)
    lines = [f"# {heading}", "",
             f"[Protocol](../../docs/{page}.md) / [Registration]({receipt}.json) / "
             f"[Previous phase]({previous}.md) / [Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)",
             "", f"{campaign.starts(history[looplaw.AFTER:])} of {looplaw.MAX_STARTS} starts used, including continuations. "
             "Each round is one IsoFLOP slice: loop counts at matched training FLOPs. L* is the vertex of a "
             "quadratic through mean log held-out hard loss against log2 loops; edges count at the best "
             "measured loop count.", "", "## Pre-registered decisions", "", *decisions, "",
             "## Slices", "", "| Round | Line | Digits | Width | PFLOPs | Loops | L* | Verdict |",
             "| ---: | :---: | ---: | ---: | ---: | :--- | ---: | :--- |"]
    for entry in recent:
        q, result = entry["question"], entry["outcome"]
        best = f"{result['optimal_loops']:.2f}" if "optimal_loops" in result else "-"
        lines.append(f"| {entry['round']} | {q['line']} | {q['digits']} | {q['width']} | {q['target'] / 10:g} | "
                     f"{'/'.join(map(str, q['loops']))} | {best} | {result['verdict']} |")
    lines.append("")
    for entry in recent:
        n, q, result = entry["round"], entry["question"], entry["outcome"]
        label = f"round-{n:02}"
        plan = read(folder / label / "plan.json")["design"]
        done = read(folder / label / "complete.json")
        selection = read(folder / label / "selection.json")["selection"]
        lines += [f"## Round {n}: {looplaw.title(q)}", "", entry["why"], ""]
        if done["tests"]:
            if followup:
                scores = transferlaw.scores(entry)
                lines += [f"Measured winner: {scores['winner']}; learnable panel: {scores['learnable']}. "
                          f"Absolute log2 errors: bounded {scores['errors']['bounded']:.3f}, "
                          f"compute {scores['errors']['compute']:.3f}. "
                          f"Reserve log loss ratio: {scores['regret']['reserve']:.3f}.", ""]
            seeds = ", ".join(f"{v:.2f}" for v in result["seed_optima"])
            lines += [f"**{result['verdict']}**: L* = {result['optimal_loops']:.2f} at "
                      f"{result['flops'] / 1e15:.3f} PFLOPs (per-seed {seeds}).", "",
                      *looplaw.measurements(plan, done["tests"], selection["rates"]), ""]
        else:
            lines += [f"**{result['verdict']}**. Validation pilots only; no held-out claim.", ""]
        lines += [f"[Plan]({label}/plan.json) / [Pilots]({label}/selection.json) / "
                  f"[Per-seed evidence]({label}/complete.json)", ""]
    final = read(folder / f"round-{recent[-1]['round']:02}" / "complete.json")
    return lines + ["## Next decision", "", final["lesson"], ""]


def report(folder: Path, origin: dict, history: list[dict]) -> None:
    grid = history[-1]["question"].get("grid")
    if grid in ("coverage", "loop-law"):
        name, build = ("coverage.md", coverage_report) if grid == "coverage" else ("loop-law.md", law_report)
        if history[-1]["question"].get("study") == transferlaw.POLICY:
            name = "transfer-law.md"
        path = folder / name
        path.with_suffix(".tmp").write_text("\n".join(build(folder, history)), encoding="utf-8")
        path.with_suffix(".tmp").replace(path)
        return
    scale = history[-1]["question"].get("grid") == "scale"
    agenda = history[-1]["question"].get("grid") == "lower" or scale
    offset = frontier.AFTER if scale else campaign.REVIEWED_ROUNDS if agenda else 0
    lines = ["# Local scaling campaign", "",
             "Each comparison was chosen from prior evidence. Results are conditional on the registered "
             "training recipes; no scaling law is assumed. Gaps are candidate minus reference.", ""]
    if scale:
        lines[0] = "# Loop placement and scale"
        lines += ["[Prior results](factory.md) / [Registration](scale.json) / "
                  "[Policy](../../docs/scaling-campaign.md#placement-and-scale) / "
                  "[Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)", "",
                  f"{campaign.starts(history[offset:])} of {campaign.MAX_ROUNDS} new starts used. "
                  "Primary: lower held-out hard loss in nats per output token. "
                  "Accuracy is secondary. Paired intervals are unadjusted. "
                  "Wall time excludes resource waits and separate scoring.", ""]
        if (folder / "c95.json").is_file():
            lines += ["[Compute to 95%](../../docs/scaling-campaign.md#h20-compute-to-95) "
                      "([handoff](c95.json)) uses repeated validation crossings for its decisions, "
                      "not final test loss. All other comparisons retain the original rule.", ""]
    elif agenda:
        lines[0] = "# Factory review: lower-rate controls"
        lines += ["[Prior stop](review-2026-12-17.md) / [Registration](factory.json) / "
                  "[Policy](../../docs/scaling-campaign.md#factory-queue) / "
                  "[Feedback](https://github.com/sidagarwal-labs/portfolio/issues/177)", "",
                  "Generated from replayed local evidence. Intervals are exploratory, not adjusted for multiple "
                  "comparisons. Job time excludes admission waits and held-out scoring.", ""]
        if (folder / "timing.json").is_file():
            lines += [f"[Window policy](timing.json): {campaign.starts(history)} of {campaign.MAX_ROUNDS} "
                      f"starts used for {len(history)} comparisons, including recovery and continuations.", ""]
    elif "four_minus_two_points" in origin:
        lines += [f"Starting evidence: Experiment 12 four minus two loops at 768k: "
                  f"{origin['four_minus_two_points']:+.2f} points ({origin['loop_verdict']}). "
                  f"Experiment 13 retained batch {origin['batch']} for the transfer decision.", ""]
    for r in history[offset:]:
        q, finding = r["question"], r["outcome"]
        label = f"round-{r['round']:02}"
        title = frontier.TITLES[q["axis"]] if scale else q["axis"]
        lines += [f"## Round {r['round']}: {title} at {q['digits']} digits, {q['budget']:,} reference block-steps",
                  "", r["why"], "", f"- Reference: {r['arms']['reference']}.",
                  f"- Candidate: {r['arms']['candidate']}.",
                  f"- Prior direction: {r['prediction'] or 'no directional prediction'}.",
                  "", f"Decision: **{finding['verdict']}**."]
        if "gap" in finding:
            if scale:
                low, high = finding["loss_interval"]
                lines.append(f"Loss gap {finding['loss_gap']:+.4f}, paired 95% interval [{low:+.4f}, {high:+.4f}], "
                             f"candidate lower in {finding['lower_loss_pairs']}/5 pairs.")
            low, high = finding["interval"]
            left, right = finding["means"]
            lines.append(f"Hard test accuracy: {left['test_hard']:.2f}% vs {right['test_hard']:.2f}%. "
                         f"Gap {finding['gap']:+.2f} points, paired 95% interval "
                         f"[{low:+.2f}, {high:+.2f}], {finding['positive_pairs']}/5 positive. "
                         f"Learned: {finding['learned'][0]}/5 vs {finding['learned'][1]}/5. "
                         f"Hard loss {left['test_loss']:.4f} vs {right['test_loss']:.4f}; "
                         f"mean wall seconds {left['wall_seconds']:.1f} vs {right['wall_seconds']:.1f}. "
                         f"Median speed ratio {finding['median_speedup']:.2f}x.")
        else:
            lines.append("Validation screen only; no held-out claim.")
        if agenda:
            selection = read(folder / label / "selection.json")
            complete = read(folder / label / "complete.json")
            if r["round"] == RECOVERED_ROUND and (folder / label / "recovery.json").is_file():
                lines += ["", f"[One-time recovery]({label}/recovery.json): 17 trials retained. "
                          "The final seed restarted from initialization after a wall timeout. "
                          "The original 8,400 interrupted updates are additional to the job totals below."]
            if "continuation" in complete:
                lines += ["", f"Deferred after {complete['continuation']['completed']} completed trials. "
                          "A second admission verified the prefix and ran only unstarted work."]
            rates = selection["selection"]["rates"]
            pilots, tests = selection["pilots"], complete["tests"]
            if "c95" in finding:
                timing = finding["c95"]
                design = read(folder / label / "plan.json")["design"]
                lines += compute95.table(design, tests)
                lines += ["", f"Paired C95 rule: {timing['eligible']}/5 eligible; "
                          f"{timing['reference']}/5 favor fewer and {timing['candidate']}/5 favor more passes.", ""]
            if scale and tests:
                for name in ("reference", "candidate"):
                    arm = [t for t in tests if t["arm"] == name]
                    coverage = (f"; mean distinct pairs seen {statistics.mean(t['pool_unique_seen'] for t in arm):,.0f}"
                                if "pool_unique_seen" in arm[0] else "")
                    lines.append(f"{name.title()}, common cascades 2-7: "
                                 f"{statistics.mean(t['common_accuracy'] for t in arm):.2f}% accuracy, "
                                 f"{statistics.mean(t['common_loss'] for t in arm):.4f} loss{coverage}.")
            train = sum(row["train_seconds"] for row in pilots + tests)
            pilot_wall, test_wall = [sum(row["wall_seconds"] for row in rows) for rows in (pilots, tests)]
            flops = sum(row["estimated_flops"] for row in pilots + tests)
            if r["prediction"] and finding["verdict"] in campaign.DECISIVE:
                match = "matched" if r["prediction"] == finding["verdict"] else "contradicted"
                lines.append(f"The fresh comparison {match} the predicted direction.")
            lines += ["", f"Selected validation rates: {rates['reference']:g} vs {rates['candidate']:g}. "
                      f"Training {train / 3600:.3f} h ({flops / 1e15:.2f} estimated PFLOPs); "
                      f"pilot / confirmation job time {pilot_wall / 3600:.3f} / {test_wall / 3600:.3f} h.",
                      "", f"**Decision for the next trial:** {complete['lesson']}", ""]
            if "paired_with" in q:
                lines += panel_contrasts(folder, q["paired_with"], tests)
        lines += [f"[Plan]({label}/plan.json) / [Selection]({label}/selection.json) / "
                  f"[Evidence]({label}/complete.json)", ""]
    question, reason = campaign.next_question(origin, history, agenda=agenda, scale=scale,
                                              c95=(folder / "c95.json").is_file())
    lines += ["## Next decision", "", reason, ""]
    if question:
        lines += [f"Next comparison: {question['axis']}, {question['digits']} digits, "
                  f"{question['budget']:,} reference block-steps.", ""]
    path = folder / ("scale.md" if scale else "factory.md" if agenda else "analysis.md")
    path.with_suffix(".tmp").write_text("\n".join(lines), encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


def long_carry_score(plan: dict, complete: dict) -> str:
    """H19 is a secondary prediction on verified pairs, never a training decision."""
    q = plan["question"]
    digits = q["digits"]
    if (q["grid"] != "scale" or q["axis"] != "passes" or digits not in H19_DIGITS
            or q["layout"] not in ("middle", "late") or plan["round"] <= H19_AFTER):
        raise ValueError("Not a registered long-carry comparison")
    verdict = complete["outcome"]["verdict"]
    if verdict in ("cost-limited", "learning-limited", "ceiling"):
        return f"unscored ({verdict})"

    def bands(row: dict) -> tuple[float, float]:
        short = row["common_loss"]
        # The published hard mean covers d-2 equally weighted buckets, including the six short ones.
        long = ((digits - 2) * row["test_loss"] - 6 * short) / (digits - 8)
        if not all(math.isfinite(loss) and loss >= 0 for loss in (short, long)):
            raise ValueError("Invalid held-out cascade loss")
        return short, long

    rows = {(t["arm"], t["seed"]): t for t in complete["tests"]}
    learned = support = worse = shorter = 0
    for seed in plan["design"]["confirmation_seeds"]:
        a, b = rows["reference", seed], rows["candidate", seed]
        if min(a["validation_c0"], b["validation_c0"]) < 90:
            continue
        learned += 1
        s3, l3 = bands(a)
        s5, l5 = bands(b)
        if not max(s3, s5) or not max(l3, l5):
            return "unscored (loss floor)"
        short = round(100 * (s3 - s5) / max(s3, s5), 6)
        long = round(100 * (l3 - l5) / max(l3, l5), 6)
        extra = round(long - short, 6)
        support += long >= 5 and extra >= 5
        worse += long <= -5
        shorter += extra <= -5
    if learned < 4:
        return "unscored (too few learned pairs)"
    if support >= 4:
        return f"supported ({support}/5 pairs)"
    if max(worse, shorter) >= 4:
        return f"opposed ({max(worse, shorter)}/5 pairs)"
    return f"inconclusive ({support}/5 support)"


def readme_summary(root: Path, revision: str, number: int) -> str:
    """Check the compact receipts at the published revision, never an in-flight trial."""
    def receipt(path: str) -> dict:
        return json.loads(factory_review.command("git", "--no-pager", "show",
                                                 f"{revision}:results/campaign/{path}", cwd=root))

    def title(q: dict) -> str:
        if q["grid"] != "scale" or q["digits"] not in frontier.STEPS:
            raise ValueError("Unknown placement and scale question")
        return f"{frontier.TITLES[q['axis']]} on {q['digits']:d} digits"

    scale_pin = receipt("scale.json")["controller_revision"]
    followup = number > transferlaw.AFTER
    if followup:
        registration = receipt("transferlaw.json")
        if (registration != transfer_receipt(registration["controller_revision"])
                or receipt("looplaw.json")["controller_revision"] != LAW_CONTROLLER):
            raise ValueError("Invalid published loop-transfer handoff")

    def verified(n: int, plan: dict) -> dict:
        q, design = plan["question"], plan["design"]
        pin = scale_pin
        if n > transferlaw.AFTER:
            if plan.get("policy") != looplaw.POLICY or q.get("study") != transferlaw.POLICY:
                raise ValueError("Unexpected published transfer policy")
            pin = registration["controller_revision"]
        elif n > looplaw.AFTER:
            handoff = receipt("looplaw.json")
            if (handoff["policy"] != looplaw.POLICY or plan.get("policy") != looplaw.POLICY
                    or handoff["previous_revision"] != COVERAGE_CONTROLLER or handoff["after_round"] != looplaw.AFTER
                    or handoff["parent_sha256"] != LIMIT_STOP_SHA256 or q.get("grid") != "loop-law"):
                raise ValueError("Invalid published loop-law handoff")
            pin = handoff["controller_revision"]
        elif n > coverage.AFTER:
            handoff = receipt("coverage.json")
            if (handoff["policy"] != coverage.POLICY or plan.get("policy") != coverage.POLICY
                    or handoff["previous_revision"] != C95_CONTROLLER or handoff["after_round"] != coverage.AFTER
                    or handoff["parent_sha256"] != COST_STOP_SHA256 or q != coverage.question(n)):
                raise ValueError("Invalid published coverage handoff")
            pin = handoff["controller_revision"]
        elif plan.get("policy") == frontier.C95_POLICY:
            handoff = receipt("c95.json")
            if (handoff["policy"] != frontier.C95_POLICY or handoff["previous_revision"] != scale_pin
                    or handoff["after_round"] != frontier.C95_AFTER or n <= frontier.C95_AFTER):
                raise ValueError("Invalid published C95 handoff")
            pin = handoff["controller_revision"]
        elif q["axis"] in frontier.C95_PAIRS:
            raise ValueError("Unregistered C95 comparison")
        if (plan["round"] != n or plan["source"]["git_commit"] != pin
                or plan["source"]["git_dirty"] is not False or design != campaign.design(q, n)):
            raise ValueError("Published plan does not match the registered comparison")
        selection = receipt(f"round-{n:02}/selection.json")
        complete = receipt(f"round-{n:02}/complete.json")
        picked = campaign.select(design, selection["pilots"])
        tests = complete["tests"]
        if (picked != selection["selection"] or (picked["skip"] and tests)
                or any(row["lr"] != picked["rates"][row["arm"]] for row in tests)):
            raise ValueError("Published tests disagree with validation selection")
        finding = ({"verdict": picked["skip"]} if picked["skip"] else
                   outcome(q, tests, design["confirmation_seeds"]))
        if finding != complete["outcome"]:
            raise ValueError("Published comparison does not reproduce")
        return complete

    folder = f"round-{number:02}"
    plan = receipt(f"{folder}/plan.json")
    if number > looplaw.AFTER:
        def next_slice(entries: list[dict]) -> tuple[dict | None, str]:
            if followup:
                return transferlaw.next_question(entries)
            return looplaw.next_question([{}] * looplaw.AFTER + entries)

        recent = []
        after = transferlaw.AFTER if followup else looplaw.AFTER
        for n in range(after + 1, number + 1):
            study = plan if n == number else receipt(f"round-{n:02}/plan.json")
            # Each published slice must be exactly the one its verified predecessors selected.
            if study["question"] != next_slice(recent)[0]:
                raise ValueError("Published loop-law slice is out of registered order")
            complete = verified(n, study)
            recent.append({"question": study["question"], "outcome": complete["outcome"]})
        successor, lesson = next_slice(recent)
        if complete["next"] != successor:
            raise ValueError("Unexpected loop-law successor")
        q, finding = plan["question"], complete["outcome"]
        verdict = finding["verdict"]
        if "optimal_loops" in finding:
            verdict += f", L\\* = {finding['optimal_loops']:.2f} loops"
        lines = [f"[Round {number}](results/campaign/{folder}/complete.json) · {looplaw.title(q)}: **{verdict}**."]
        if complete["tests"]:
            lines.append("Held-out hard loss by loops: " + ", ".join(
                f"{m['loops']}: {m['test_loss_geomean']:.4f}" for m in finding["means"]) + ".")
        else:
            lines.append("Validation pilots only; no held-out result.")
        page = "transfer-law" if followup else "loop-law"
        decisions = transferlaw.forecast(recent) if followup else looplaw.forecast(recent)
        lines += ["", *[line for line in decisions if not line.startswith("- ")], ""]
        if complete["next"] is not None:
            lines.append(f"[Next slice](results/campaign/{page}.md#next-decision): "
                         f"{looplaw.title(complete['next'])}.")
        else:
            lines.append(f"[Final report](results/campaign/{page}.md). {lesson}")
        return "\n".join(lines)
    complete = verified(number, plan)
    q, finding = plan["question"], complete["outcome"]
    if number > coverage.AFTER:
        recent = []
        for n in range(coverage.AFTER + 1, number + 1):
            study = plan if n == number else receipt(f"round-{n:02}/plan.json")
            result = complete if n == number else verified(n, study)
            recent.append({"question": study["question"], "outcome": result["outcome"]})
        walk = q["axis"] == "pointer"
        names = ("untied", "looped", "written") if walk else ("three passes", "five passes", "one pass")
        verdict = {"reference": names[0] + " favored", "candidate": names[1] + " favored",
                   "inconclusive": "inconclusive", "learning-limited": "learning-limited",
                   "cost-limited": "cost-limited"}[finding["verdict"]]
        lines = [f"[Round {number}](results/campaign/{folder}/complete.json) · {coverage.title(q)}: **{verdict}**."]
        if complete["tests"]:
            values = [f"{name} {m['test_hard']:.2f}%" for name, m in zip(names, finding["means"], strict=True)]
            lines.append("Hard test accuracy: " + ", ".join(values) + ".")
        else:
            lines.append("Validation pilots only; no held-out result.")
        forecasts = coverage.forecast(recent)
        lines += ["", forecasts[0], ""]
        if complete["next"] is not None:
            if complete["next"] != coverage.question(number + 1):
                raise ValueError("Unexpected coverage successor")
            lines.append(f"[Next comparison](results/campaign/coverage.md#next-decision): "
                         f"{coverage.title(complete['next'])}.")
        else:
            if number == coverage.LAST and len(forecasts) > 1:
                lines += [forecasts[-1], ""]
            lines.append("[Final report](results/campaign/coverage.md). No successor registered.")
        return "\n".join(lines)
    labels = {"candidate": "candidate favored", "reference": "reference favored", "inconclusive": "inconclusive",
              "cost-limited": "cost-limited", "learning-limited": "learning-limited", "ceiling": "both at ceiling"}
    lines = [f"[Round {number}](results/campaign/{folder}/complete.json) \u00b7 {title(q)}: "
             f"**{labels[finding['verdict']]}**."]
    if "c95" in finding:
        timing = finding["c95"]
        lines.append(f"[C95](results/campaign/scale.md): {timing['eligible']}/5 eligible pairs, "
                     f"{timing['candidate']}/5 favor more passes, {timing['reference']}/5 favor fewer.")
    if complete["tests"]:
        a, b = finding["means"]
        lines.append(f"Hard loss (reference vs. candidate): {a['test_loss']:.4f} vs. {b['test_loss']:.4f} nats/token.")
    else:
        lines.append("Validation screen only; no held-out result.")
    if complete["next"] is not None:
        lines += ["", f"[Next question](results/campaign/scale.md#next-decision): {title(complete['next'])}."]

    scores, timing_scores = {}, {}
    for n in range(H19_AFTER + 1, number + 1):
        study = plan if n == number else receipt(f"round-{n:02}/plan.json")
        question = study["question"]
        digits = question["digits"]
        if question["axis"] == "c95-deep":
            if digits in timing_scores:
                raise ValueError("Duplicate C95 comparison")
            result = complete if n == number else verified(n, study)
            label = labels[result["outcome"]["verdict"]]
            if result["outcome"]["verdict"] in campaign.DECISIVE:
                label = "five favored" if result["outcome"]["verdict"] == "candidate" else "three favored"
            timing_scores[digits] = f"[{digits} digits](results/campaign/round-{n:02}/complete.json) {label}"
            continue
        if question["axis"] != "passes" or digits not in H19_DIGITS:
            continue
        if digits in scores:
            raise ValueError("Duplicate long-carry comparison")
        result = complete if n == number else verified(n, study)
        link = f"results/campaign/round-{n:02}/complete.json"
        scores[digits] = f"[{digits} digits]({link}) {long_carry_score(study, result)}"
    progress = "; ".join(scores.get(d, f"{d} digits untested") for d in H19_DIGITS)
    lines += ["", f"[Long-carry prediction](docs/scaling-campaign.md#h19-long-carry-prediction): {progress}."]
    if timing_scores:
        progress = "; ".join(timing_scores.get(d, f"{d} digits untested") for d in frontier.STEPS)
        lines += ["", f"[C95, three vs. five passes](docs/scaling-campaign.md#h20-compute-to-95): {progress}."]
    return "\n".join(lines)


def watch_readme(root: Path, log: efficiency.Log) -> None:
    previous = None
    blocked = False
    while True:
        end = campaign.limits((root / "results" / "campaign" / "looplaw.json").is_file())[0]
        running = (root / "runs" / "campaign-controller.lock").exists() and datetime.now(timezone.utc) < end
        try:
            revision, number = factory_review.published_scale(root)
            if revision != previous:
                summary = readme_summary(root, revision, number)
                changed = factory_review.publish_readme(root, revision, number, summary)
                log(f"README {'published' if changed else 'current'} through round {number}")
                previous = revision
            blocked = False
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
            log(f"README publication pending: {error}")
            if not blocked:
                factory_review.notify("readme", log)
            blocked = True
            if not running:
                raise
        if not running:
            return
        time.sleep(RECHECK_SECONDS)


def execute(root: Path, registration: dict, history: list[dict], device: torch.device,
            deadline: float, log: efficiency.Log, *, resume: bool = False) -> None:
    folder = root / "results" / "campaign" / f"round-{registration['round']:02}"
    pending, used = campaign.window_files(root, registration["round"])
    if resume:
        if "start" not in registration or used.exists() or read(folder / "plan.json") != registration:
            raise ValueError("Unregistered or already consumed continuation")
        pending.rename(used)
    else:
        if pending.exists() or used.exists() or any((root / "runs").glob(f"campaign-{registration['round']:02}-*")):
            raise ValueError("Prior trial directories exist for the proposed round; inspect before continuing")
        folder.mkdir(parents=True, exist_ok=False)
        freeze(folder / "plan.json", registration)
    log(f"Stage research: round {registration['round']} - {registration['why']}")
    try:
        result = compare_round(root, folder, registration, device, deadline, log)
    except factory.AdmissionTimeout:
        if resume or not pending.is_file():
            raise
        return
    verify_source(registration["source"], device)
    if result != compare_round(root, folder, registration, None, 0, log):
        raise ValueError("Fresh measurements failed independent file replay")
    history.append(summary(registration, result))
    law = registration.get("policy") == looplaw.POLICY
    transfer = registration.get("policy") == coverage.POLICY or law
    scale = registration["question"].get("grid") == "scale" or transfer
    agenda = registration["question"].get("grid") == "lower" or scale
    question, lesson = campaign.next_question(registration["origin"], history, agenda=agenda, scale=scale,
                                              c95=registration.get("policy") == frontier.C95_POLICY or transfer,
                                              transfer=transfer, law=law,
                                              followup=registration["question"].get("study") == transferlaw.POLICY)
    freeze(folder / "complete.json", {**result, "next": question, "lesson": lesson})
    if not agenda:
        report(folder.parent, registration["origin"], history)
    log(f"Round {registration['round']}: {result['outcome']['verdict']}. {lesson}")


def require_deferred(root: Path, folder: Path, change: dict | None) -> None:
    if not change or "timing_revision" not in change or not (folder / "plan.json").is_file():
        raise ValueError(f"Incomplete {folder.name}; inspect before continuing")
    plan = read(folder / "plan.json")
    pending, used = campaign.window_files(root, plan["round"])
    most = campaign.limits(plan.get("policy") == looplaw.POLICY)[2]
    if (plan["round"] <= RECOVERED_ROUND or plan["start"] >= most
            or folder.name != f"round-{plan['round']:02}" or not pending.is_file() or used.exists()
            or read(pending)["plan_sha256"] != sha256(folder / "plan.json")):
        raise ValueError(f"Incomplete {folder.name}; inspect before continuing")


def disposition(root: Path, now: datetime) -> tuple[str, str]:
    """Cheap scheduling check. The child verifies all evidence before admitting any GPU work."""
    phase = (root / "results" / "campaign" / "looplaw.json").is_file()
    end, window, most = campaign.limits(phase)
    if now + window > end:
        return "done", "Campaign window closed"
    runs = root / "runs"
    if (runs / "research.pause").exists():
        return "wait", "local pause requested"
    if (runs / "research-factory.lock").exists() or any(runs.glob("exp*.lock")):
        return "wait", "existing study or controller owns the GPU queue"
    if not (root / "results" / "experiment-13" / "complete.json").is_file():
        log = runs / "exp13-pipeline.log"
        if log.exists() and "Stopped:" in log.read_text(encoding="utf-8"):
            raise ValueError("Experiment 13 stopped; inspect the handoff before continuing")
        return "wait", "Experiment 13 evidence not yet complete"
    slot = campaign.slot(now, law=phase)
    if slot is None:
        return "wait", "first campaign slot"
    rounds = campaign.round_folders(root / "results" / "campaign")
    change = continuation(root)
    if rounds:
        latest = rounds[-1]
        if not (latest / "complete.json").is_file():
            require_deferred(root, latest, change)
        else:
            complete = read(latest / "complete.json")
            handoff = change and (("factory_revision" in change and len(rounds) == campaign.REVIEWED_ROUNDS)
                                  or ("scale_revision" in change and len(rounds) == frontier.AFTER)
                                  or ("coverage_revision" in change and len(rounds) == coverage.AFTER)
                                  or ("law_revision" in change and len(rounds) == looplaw.AFTER)
                                  or ("followup_revision" in change and len(rounds) == transferlaw.AFTER))
            if complete["next"] is None and not handoff:
                return "done", complete["lesson"]
        offset = (looplaw.AFTER if change and "law_revision" in change
                  else frontier.AFTER if change and "scale_revision" in change else 0)
        if len(rounds) - offset >= most:
            return "done", "Registered campaign limit reached"
        last = read(latest / "plan.json")
        if last.get("cadence") == "continuous" and not change:
            raise ValueError("Missing campaign cadence handoff")
        if change:
            if datetime.fromisoformat(last["slot"]) >= now:
                return "wait", "local clock has not advanced past the last admission"
            slot = now
        elif datetime.fromisoformat(last["slot"]) >= slot:
            return "wait", "this slot already ran"
    hold = factory.local_hold(root) or factory.published_hold()
    return ("wait", hold) if hold else ("ready", slot.isoformat())


def advance(root: Path, log: efficiency.Log) -> None:
    runs = root / "runs"
    status, reason = disposition(root, datetime.now(timezone.utc))
    if status != "ready":
        log(f"Waiting: {reason}")
        return
    with study_lock(runs / "research-factory.lock"), study_lock(runs / "exp12.lock"):
        origin = verify_handoff(root)
        history, parent = replay(root, origin, allow_deferred=True)
        change = continuation(root)
        law = bool(change and "law_revision" in change)
        end, window, _ = campaign.limits(law)
        now = datetime.now(timezone.utc)
        deadline = time.monotonic() + window.total_seconds()
        slot = campaign.slot(now, law=law)
        if change and slot:
            slot = now
        if not slot or (history and datetime.fromisoformat(history[-1]["slot"]) >= slot):
            return
        hold = factory.local_hold(root) or factory.published_hold()
        if hold:
            log(f"Waiting: {hold}")
            return
        device = resolve_device("cuda")
        source = environment(device)
        if source["git_dirty"] is not False or not source["git_commit"]:
            raise ValueError("The pinned campaign source changed")
        if history:
            expected = read(root / "results" / "campaign" / "round-01" / "plan.json")["source"]
            if change:
                expected = {**expected, "git_commit": controller(change)}
            if source != expected:
                raise ValueError("Resume only with the registered campaign source and runtime")
        folder = root / "results" / "campaign" / f"round-{len(history) + 1:02}"
        resume = folder.exists()
        if resume:
            require_deferred(root, folder, change)
            slot = datetime.fromisoformat(read(folder / "plan.json")["slot"])
        registration = register(origin, history, source, slot, parent, continuous=change is not None,
                                agenda=bool(change and "factory_revision" in change),
                                timed=bool(change and "timing_revision" in change),
                                scale=bool(change and "scale_revision" in change),
                                c95=bool(change and "c95_revision" in change),
                                transfer=bool(change and "coverage_revision" in change), law=law,
                                followup=bool(change and "followup_revision" in change))
        if datetime.now(timezone.utc) + window > end:
            return
        execute(root, registration, history, device, deadline, log, resume=resume)


def watch(root: Path, pin: dict, log: efficiency.Log) -> None:
    last = None
    change = continuation(root)
    if change and pin["git_commit"] != controller(change):
        raise ValueError("Use the registered controller worktree")
    agenda = bool(change and "factory_revision" in change)
    folder = root / "results" / "campaign"
    publication_blocked = False
    while True:
        if continuation(root) != change:
            raise ValueError("Campaign cadence changed while the supervisor was running")
        status, reason = disposition(root, datetime.now(timezone.utc))
        if status == "done":
            if agenda:
                event = ("window" if reason == "Campaign window closed" else
                         "timing" if reason.startswith(("Pilot timing", "Two projected")) else "finished")
                factory_review.notify(event, log)
            log(f"Done: {reason}")
            return
        if status == "ready":
            verify_source(pin, torch.device("cpu"))
            before = len(list(folder.glob("round-*/complete.json")))
            log("Stage research: verifying prior evidence before training")
            # Release the CUDA context and all its memory when this comparison finishes.
            subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--root", str(root),
                            "--advance"], cwd=CODE_ROOT, check=True)
            if agenda and len(list(folder.glob("round-*/complete.json"))) != before:
                log("Stage research: CPU review and publication")
                verify_source(pin, torch.device("cpu"))
                origin = verify_handoff(root)
                history, _ = replay(root, origin)
                if len(history) != before + 1 or continuation(root) != change:
                    raise ValueError("Unexpected round count or changed factory handoff during review")
                report(folder, origin, history)
                try:
                    factory_review.publish(root, len(history))
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    log(f"Publication pending: {error}")
                    if not publication_blocked:
                        factory_review.notify("publication", log)
                    publication_blocked = True
                else:
                    publication_blocked = False
                    log(f"Published: verified through round {len(history)}")
            last = None
        elif reason != last or change:
            log(f"Waiting: {reason}")
            last = reason
        time.sleep(RECHECK_SECONDS if change else factory.POLL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--watch", action="store_true")
    action.add_argument("--watch-readme", action="store_true", help="refresh only the published README comparison")
    action.add_argument("--advance", action="store_true", help=argparse.SUPPRESS)
    action.add_argument("--audit", action="store_true")
    action.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.root.resolve()
    if args.watch_readme:
        log = timestamped_log(root / "runs" / "factory-readme-console.log")
        with study_lock(root / "runs" / "factory-readme.lock"):
            watch_readme(root, log)
        return
    if args.smoke:
        with tempfile.TemporaryDirectory(prefix="campaign-smoke-") as tmp:
            origin = {"batch": 64, "loop_verdict": "inconclusive"}
            device = torch.device("cpu")
            for i in range(2):
                history, parent = replay(Path(tmp), origin, smoke=True)
                plan = register(origin, history, environment(device), campaign.START + i * campaign.SLOT,
                                parent, smoke=True)
                execute(Path(tmp), plan, history, device, time.monotonic() + 600, print)
            history, _ = replay(Path(tmp), origin, smoke=True)
            print("SMOKE ONLY:", campaign.next_question(origin, history))
        return
    if args.audit:
        origin = verify_handoff(root)
        history, parent = replay(root, origin)
        change = continuation(root)
        print(json.dumps({"origin": origin, "verified_rounds": len(history), "last_sha256": parent,
                          "next": campaign.next_question(origin, history,
                                                         agenda=bool(change and "factory_revision" in change),
                                                         scale=bool(change and "scale_revision" in change),
                                                         c95=bool(change and "c95_revision" in change),
                                                         transfer=bool(change and "coverage_revision" in change),
                                                         law=bool(change and "law_revision" in change),
                                                         followup=bool(change and "followup_revision" in change))},
                         indent=2))
        return
    if not (args.watch or args.advance):
        status, reason = disposition(root, datetime.now(timezone.utc))
        end = campaign.limits((root / "results" / "campaign" / "looplaw.json").is_file())[0]
        print(json.dumps({"status": status, "reason": reason,
                          "supervisor_lock": (root / "runs" / "campaign-controller.lock").exists(),
                          "end": end.isoformat()}))
        return
    pin = environment(torch.device("cpu"))
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                     cwd=CODE_ROOT, text=True).strip()
    if not pin["git_commit"] or pin["git_dirty"] is not False or CODE_ROOT == root or branch != "HEAD":
        raise ValueError("Use a clean detached registration worktree with --root for shared outputs")
    log = timestamped_log(root / "runs" / "campaign-pipeline.log")
    if args.advance:
        advance(root, log)
        return
    with study_lock(root / "runs" / "campaign-controller.lock"):
        try:
            watch(root, pin, log)
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
            if (root / "results" / "campaign" / "factory.json").is_file():
                factory_review.notify("stopped", log)
            log(f"Stopped: {error}")
            raise


if __name__ == "__main__":
    main()
