"""H25, the update gate: freeze forecasts for the remaining loop-law slices, then score them.

A confirmation run "learns" when its final validation cascade-0 accuracy is at least 90% (the H22
`learned` flag). H25 claims learning is decided by the number of optimizer updates relative to a
threshold that grows with task length and model size, not by training compute or loop count directly.

    python scripts/update_gate.py freeze   # once, before the scored slices run
    python scripts/update_gate.py score    # after H22 finishes, or at any point for a provisional score
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loopbudget import looplaw  # noqa: E402
from loopbudget.train import TrainConfig, training_flops  # noqa: E402

CAMPAIGN = ROOT / "results" / "campaign"
OUT = ROOT / "results" / "update-gate"
FIT_ROUNDS = range(81, 96)  # H22 slices 1-15.
FIRST_FORECAST = 97  # Slice 17 onward is forecast.
# Rounds 97 and 98 started before this registration was public, so scoring starts at round 99.
FIRST_SCORED = 99
LEARNED = 90.0
RIDGE = 1.0
CLIP = (0.02, 0.98)
MIN_RUNS = 48
MIN_ACCURACY = 0.80
MODELS = ("gate", "compute")
REPORTED = ("free",)


def features(model: str, *, updates: float, flops: float, digits: int, width: int, loops: int) -> list[float]:
    d = math.log2(digits / 8)
    n = math.log2(looplaw.parameters(width) / looplaw.parameters(128))
    if model == "gate":
        return [1.0, math.log2(updates), d, n]
    if model == "compute":
        return [1.0, math.log2(flops / 1e15), d, n]
    if model == "free":
        return [1.0, math.log2(flops / 1e15), math.log2(loops), d, n]
    raise ValueError(model)


def round_runs(number: int) -> tuple[dict, dict, list[dict]]:
    folder = CAMPAIGN / f"round-{number}"
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    done = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    q = plan["question"]
    runs = [{"round": number, "line": q["line"], "target": q["target"], "loops": int(t["arm"].split("-")[1]),
             "seed": t["seed"], "updates": t["updates"], "flops": t["estimated_flops"], "digits": q["digits"],
             "width": q["width"], "learned": t["validation_c0"] >= LEARNED} for t in done["tests"]]
    return plan, done, runs


def fit(runs: list[dict], model: str) -> list[float]:
    """Ridge-penalized logistic regression (intercept unpenalized), solved by Newton's method."""
    x = np.array([features(model, **{k: r[k] for k in ("updates", "flops", "digits", "width", "loops")})
                  for r in runs])
    y = np.array([float(r["learned"]) for r in runs])
    beta = np.zeros(x.shape[1])
    penalty = RIDGE * np.eye(len(beta))
    penalty[0, 0] = 0.0
    for _ in range(100):
        p = 1.0 / (1.0 + np.exp(-x @ beta))
        step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]) + penalty, x.T @ (p - y) + penalty @ beta)
        beta -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    return [float(v) for v in beta]


def probability(beta: list[float], model: str, **point) -> float:
    z = float(np.dot(beta, features(model, **point)))
    return 1.0 / (1.0 + math.exp(-z))


def threshold(beta: list[float], digits: int, width: int) -> float:
    """U*: updates at which the gate model gives a 50% chance of learning."""
    d = math.log2(digits / 8)
    n = math.log2(looplaw.parameters(width) / looplaw.parameters(128))
    return 2 ** (-(beta[0] + beta[2] * d + beta[3] * n) / beta[1])


def arm_point(digits: int, width: int, target: int, loops: int) -> dict:
    config = TrainConfig(digits=digits, width=width, loops=loops, budget=looplaw.budget(digits, width, target))
    return {"updates": config.steps, "flops": training_flops(config), "digits": digits, "width": width,
            "loops": loops}


def gate_class(probabilities: dict[int, float], window: list[int]) -> str:
    """'closed' if the second arm is predicted not to learn, 'open' if every arm is, else 'partial'."""
    if probabilities[window[1]] < 0.5:
        return "closed"
    if all(probabilities[n] >= 0.5 for n in window):
        return "open"
    return "partial"


def freeze() -> dict:
    path = OUT / "forecast.json"
    if path.exists():
        raise SystemExit(f"{path} exists; forecasts are frozen once")
    runs, sources = [], {}
    for number in FIT_ROUNDS:
        _, _, rows = round_runs(number)
        runs += rows
        sources[number] = hashlib.sha256((CAMPAIGN / f"round-{number}" / "complete.json").read_bytes()).hexdigest()
    betas = {m: fit(runs, m) for m in (*MODELS, *REPORTED)}
    slices = []
    ladder = looplaw.LADDER
    for index, (line, target) in enumerate(ladder, 1):
        if index < FIRST_FORECAST - looplaw.AFTER:
            continue
        digits, width, _ = (looplaw.LINES | looplaw.HOLDOUT)[line]
        arms = {}
        for loops in (1, 2, 4, 8, 16):
            point = arm_point(digits, width, target, loops)
            arms[loops] = {"updates": point["updates"], "flops": point["flops"],
                           **{m: probability(betas[m], m, **point) for m in (*MODELS, *REPORTED)}}
        gate = {n: a["gate"] for n, a in arms.items()}
        slices.append({"slice": index, "round": looplaw.AFTER + index, "line": line, "digits": digits,
                       "width": width, "target": target, "scored": looplaw.AFTER + index >= FIRST_SCORED,
                       "threshold_updates": threshold(betas["gate"], digits, width), "arms": arms,
                       "class_if_low_window": gate_class(gate, list(looplaw.LOOPS)),
                       "class_if_shifted_window": gate_class(gate, list(looplaw.SHIFTED))})
    record = {"hypothesis": "H25 update gate", "registered_at": datetime.now(timezone.utc).isoformat(),
              "fit_rounds": [FIT_ROUNDS.start, FIT_ROUNDS.stop - 1], "first_forecast_round": FIRST_FORECAST,
              "first_scored_round": FIRST_SCORED,
              "fit_runs": len(runs), "fit_sources_sha256": sources, "learned_threshold": LEARNED,
              "ridge": RIDGE, "clip": list(CLIP), "coefficients": betas,
              "features": {"gate": ["1", "log2 updates", "log2 digits/8", "log2 params/params128"],
                           "compute": ["1", "log2 PFLOPs", "log2 digits/8", "log2 params/params128"],
                           "free": ["1", "log2 PFLOPs", "log2 loops", "log2 digits/8", "log2 params/params128"]},
              "slices": slices}
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def log_loss(p: float, learned: bool) -> float:
    p = min(max(p, CLIP[0]), CLIP[1])
    return -math.log(p if learned else 1 - p)


def judge(rows: list[dict], window: list[int], forecast: dict, outcome: dict) -> dict:
    """One slice against its frozen forecast."""
    arms = forecast["arms"]
    predicted = gate_class({n: arms[str(n)]["gate"] for n in window}, window)
    lower = outcome["verdict"] == "lower edge"
    losses = {m: [log_loss(arms[str(r["loops"])][m], r["learned"]) for r in rows] for m in (*MODELS, *REPORTED)}
    hits = [(arms[str(r["loops"])]["gate"] >= 0.5) == r["learned"] for r in rows]
    return {"slice": forecast["slice"], "line": forecast["line"], "target": forecast["target"], "window": window,
            "gate_class": predicted, "verdict": outcome["verdict"], "optimal_loops": outcome.get("optimal_loops"),
            "learned": outcome["learned"],
            "class_correct": None if predicted == "partial" else lower == (predicted == "closed"),
            **{f"{m}_log_loss": statistics.mean(v) for m, v in losses.items()},
            "gate_accuracy": statistics.mean(hits), "run_losses": losses, "run_hits": hits}


def verdicts(per_slice: list[dict]) -> dict:
    runs = sum(len(s["run_hits"]) for s in per_slice)
    result: dict = {"runs": runs}
    if runs < MIN_RUNS:
        result["h25_1"] = f"inconclusive: fewer than {MIN_RUNS} scored runs"
    else:
        mean = {m: statistics.mean(v for s in per_slice for v in s["run_losses"][m]) for m in (*MODELS, *REPORTED)}
        accuracy = statistics.mean(h for s in per_slice for h in s["run_hits"])
        wins = sum(s["gate_log_loss"] < s["compute_log_loss"] for s in per_slice)
        ok = mean["gate"] < mean["compute"] and accuracy >= MIN_ACCURACY and wins * 2 > len(per_slice)
        result |= {**{f"{m}_log_loss": v for m, v in mean.items()}, "gate_accuracy": accuracy,
                   "gate_slice_wins": wins, "h25_1": "supported" if ok else "not supported"}
    called = [s for s in per_slice if s["class_correct"] is not None]
    if len(called) < 3 or {s["gate_class"] for s in called} != {"open", "closed"}:
        result["h25_2"] = "inconclusive: needs three called slices including both open and closed"
    else:
        right = sum(s["class_correct"] for s in called)
        allowed = 1 if len(called) >= 5 else 0
        result |= {"h25_2_correct": right, "h25_2_called": len(called),
                   "h25_2": "supported" if right >= len(called) - allowed else "not supported"}
    return result


def score(record: dict) -> dict:
    registered = datetime.fromisoformat(record["registered_at"])
    forecasts = {(s["line"], s["target"]): s for s in record["slices"]}
    scored, unscored = [], []
    for folder in sorted(CAMPAIGN.glob("round-*"), key=lambda p: int(p.name.split("-")[1])):
        number = int(folder.name.split("-")[1])
        if number < record["first_forecast_round"] or not (folder / "complete.json").exists():
            continue
        plan, done, rows = round_runs(number)
        q = plan["question"]
        s = forecasts.get((q["line"], q["target"]))
        if plan.get("policy") != looplaw.POLICY or s is None:
            continue
        verdict = done["outcome"]["verdict"]
        if not rows and verdict in ("cost-limited", "diverged"):
            unscored.append({"round": number, "slice": s["slice"], "line": q["line"],
                             "target": q["target"], "verdict": verdict})
            continue
        entry = {"round": number, **judge(rows, q["loops"], s, done["outcome"])}
        fresh = number >= record["first_scored_round"] and datetime.fromisoformat(plan["slot"]) > registered
        (scored if fresh else unscored).append(entry)
    strip = ("run_losses", "run_hits")
    return {**verdicts(scored), "slices": [{k: v for k, v in s.items() if k not in strip} for s in scored],
            "unscored": [{k: v for k, v in s.items() if k not in strip} for s in unscored]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("freeze", "score"))
    args = parser.parse_args()
    if args.action == "freeze":
        record = freeze()
        print(json.dumps({k: record[k] for k in ("registered_at", "fit_runs", "coefficients")}, indent=2))
        for s in record["slices"]:
            probs = " ".join(f"L{n}={a['gate']:.2f}" for n, a in s["arms"].items())
            print(f"slice {s['slice']:2d} {s['line']} {s['target'] / 10:g} PF U*={s['threshold_updates']:,.0f} "
                  f"{s['class_if_low_window']}/{s['class_if_shifted_window']}  {probs}")
        return
    record = json.loads((OUT / "forecast.json").read_text(encoding="utf-8"))
    result = score(record)
    (OUT / "score.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
