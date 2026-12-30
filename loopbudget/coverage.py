"""Prospective coverage, pointer traversal and width comparisons after Round 72."""

from dataclasses import replace
import math
import statistics

import torch

from loopbudget import compute95, pointer
from loopbudget.model import LoopedTransformer
from loopbudget.train import TrainConfig, training_flops


POLICY = "coverage-transfer-v1"
AFTER = 72
ARMS = ("reference", "candidate", "control")
DOSES = (0, 25, 1, 5)
WIDTHS = (128, 180, 256)
LAST = AFTER + len(DOSES) + 1 + len(WIDTHS)


def question(number: int) -> dict:
    index = number - AFTER - 1
    base = {"grid": "coverage", "batch": 64}
    if 0 <= index < len(DOSES):
        return {**base, "axis": "dose", "digits": 8, "width": 128, "percent": DOSES[index],
                "budget": 192_000, "panel": AFTER + 1}
    if index == len(DOSES):
        return {**base, "axis": "pointer", "digits": 0, "width": 128, "budget": 196_000, "panel": number}
    index -= len(DOSES) + 1
    if not 0 <= index < len(WIDTHS):
        raise ValueError("No registered coverage comparison for this round")
    return {**base, "axis": "width-transfer", "digits": 12, "width": WIDTHS[index], "percent": 1,
            "budget": 134_400, "panel": number - index}


def title(q: dict) -> str:
    if q["axis"] == "pointer":
        return "32-node pointer chasing: untied, looped and written paths"
    return (f"{q['digits']}-digit addition: {q['percent']}% targeted draws, "
            f"width {q['width']}, 1/3/5 passes")


def next_question(history: list[dict]) -> tuple[dict | None, str]:
    if len(history) < AFTER or history[AFTER - 1]["outcome"]["verdict"] != "cost-limited":
        raise ValueError("Coverage requires the reviewed cost stop")
    recent = history[AFTER:]
    if len(recent) >= 2 and all(r["outcome"]["verdict"] == "cost-limited" for r in recent[-2:]):
        return None, "Two projected time overruns. Stop for resource review."
    if len(history) >= LAST:
        return None, "Coverage and transfer comparisons complete. Stop for review."
    q = question(len(history) + 1)
    reason = {"dose": "Measure the loop advantage as hard-example coverage changes.",
              "pointer": "Separate reasoning steps from input length on a second task.",
              "width-transfer": "Test the frozen prediction at a new length and compute budget."}
    return q, f"{reason[q['axis']]} {title(q)}."


def design(q: dict, number: int, *, smoke: bool = False) -> dict:
    if q != question(number):
        raise ValueError("Unregistered coverage design")
    walk = q["axis"] == "pointer"
    if walk:
        direct = TrainConfig(digits=0, blocks=4, loops=3, placement="middle", budget=q["budget"],
                             cuda_graph=True, answer_format="pointer", evaluations=20)
        configs = (replace(direct, blocks=8, loops=1, placement="whole"), direct,
                   replace(direct, loops=1, placement="whole", answer_format="trace"))
    else:
        base = TrainConfig(digits=q["digits"], width=q["width"], blocks=4, placement="middle",
                           budget=q["budget"], lr=0.001 if q["axis"] == "dose" else 0.0003,
                           evaluations=q["budget"] // 4800, cuda_graph=True, hard_percent=q["percent"],
                           record_validation_outcomes=True)
        configs = tuple(replace(base, loops=loops) for loops in (3, 5, 1))
    costs = [training_flops(c) for c in configs]
    if max(costs) / min(costs) > 1.025:
        raise ValueError("Unmatched training compute within coverage round")
    arms = {}
    for name, config in zip(ARMS, configs, strict=True):
        if smoke:
            config = replace(config, width=16, heads=2, batch_size=4, budget=392 if walk else 120,
                             evaluations=2, eval_per_bucket=4 if walk else 24, cuda_graph=False)
        with torch.device("meta"):
            model = LoopedTransformer(config.width, config.heads, config.blocks, config.loops,
                                      config.placement, config.vocab_size)
        arms[name] = {"config": config.as_dict(), "rates": [config.lr], "steps": config.steps,
                      "parameters": sum(p.numel() for p in model.parameters()), "block_order": list(model.order),
                      "draws": config.steps * config.batch_size, "flops": training_flops(config)}
    # Freeze the same streams across doses (and a separate set across transfer widths).
    start = 10_000 + q["panel"] * 10
    return {"smoke": smoke, "arms": arms, "pilot_seeds": [start],
            "confirmation_seeds": list(range(start + 2, start + 7)),
            "test_seed": 30_000_000 + q["panel"], "test_per_bucket": 4 if smoke else 400,
            "selection_metric": "validation_loss", "matched_flops": not smoke, "policy": POLICY,
            "compute95": not walk, "task": "pointer" if walk else "addition",
            **({"primary_hops": list(pointer.HOPS[1:])} if walk else
               {"primary_cascades": list(range(2, q["digits"]))})}


def exposure(config: TrainConfig, record: dict) -> dict:
    """Check measured exposure, including naturally occurring hard examples."""
    draws = config.steps * config.batch_size
    counts = record["training_hops" if config.is_pointer else "training_cascades"]
    if (set(counts) != {str(k) for k in config.buckets} or sum(counts.values()) != draws
            or any(type(n) is not int or n < 0 for n in counts.values())):
        raise ValueError("Invalid exposure counts")
    if config.is_pointer:
        return {"hops": counts}
    reserved = record["reserved_draws"]
    active = record["training_ripples"]
    keys = {str(k) for k in range(2, config.digits)}
    if (config.hard_percent is None or reserved != draws * config.hard_percent // 100
            or set(active) != keys or sum(counts[k] for k in keys) < reserved
            or any(type(v) is not int or not 0 <= v <= counts[k] for k, v in active.items())):
        raise ValueError("Invalid hard-example accounting")
    return {"reserved": reserved, "cascades": counts, "traversed": active}


def outcome(q: dict, rows: list[dict], seeds: list[int]) -> dict:
    groups = [{r["seed"]: r for r in rows if r["arm"] == name} for name in ARMS]
    if len(rows) != 3 * len(seeds) or any(sorted(g) != seeds for g in groups):
        raise ValueError("Missing or duplicate coverage confirmations")
    walk = q["axis"] == "pointer"
    easy = "validation_one_hop" if walk else "validation_c0"
    learned = [sum(g[s][easy] >= 90 for s in seeds) for g in groups]
    paired = [min(g[s][easy] for g in groups[:2]) >= 90 for s in seeds]
    # Positive is better for the recurrent candidate; never compare teacher-forced path loss to node loss.
    ref, candidate, _ = groups
    gaps = [(candidate[s]["test_hard"] - ref[s]["test_hard"] if walk
             else ref[s]["test_loss"] - candidate[s]["test_loss"]) for s in seeds]
    margin = 5 if walk else 0.01
    verdict = "inconclusive"
    if sum(paired) < 4:
        verdict = "learning-limited"
    elif statistics.mean(gaps) >= margin and sum(ok and g > 0 for ok, g in zip(paired, gaps)) >= 4:
        verdict = "candidate"
    elif statistics.mean(gaps) <= -margin and sum(ok and g < 0 for ok, g in zip(paired, gaps)) >= 4:
        verdict = "reference"
    return {"verdict": verdict, "learned": learned, "eligible": paired, "paired_gaps": gaps,
            "means": [{key: statistics.mean(g[s][key] for s in seeds)
                       for key in ("test_hard", "test_loss", "wall_seconds")} for g in groups]}


def forecast(history: list[dict]) -> list[str]:
    """Pre-specified paired interaction and held-out predictions; no fitting on the transfer rows."""
    if any(r["question"] != question(i) for i, r in enumerate(history, AFTER + 1)):
        raise ValueError("Coverage results are missing or out of order")
    by_dose = {r["question"]["percent"]: r["outcome"] for r in history if r["question"]["axis"] == "dose"}
    if 25 not in by_dose:
        return ["H21: waiting for the paired 0% and 25% comparisons."]
    ends = [by_dose[k] for k in (0, 25)]
    if any("paired_gaps" not in o or o["verdict"] == "learning-limited" for o in ends):
        return ["H21: unscored. A required endpoint did not clear the pilot or learning checks."]
    uniform, enriched = ends
    pairs = list(zip(uniform["paired_gaps"], enriched["paired_gaps"],
                     uniform["eligible"], enriched["eligible"], strict=True))
    delta = statistics.mean(a - b for a, b, _, _ in pairs)
    wins = sum(ok and other and a > 0 and a > b for a, b, ok, other in pairs)
    reverse = sum(ok and other and a < b for a, b, ok, other in pairs)
    start, end = [statistics.mean(o["paired_gaps"]) for o in ends]
    status = "inconclusive"
    if sum(ok and other for _, _, ok, other in pairs) < 4:
        status = "learning-limited"
    elif start >= 0.01 and delta >= 0.01 and wins >= 4:
        status = "supported on the eight-digit panel"
    elif delta <= -0.01 and reverse >= 4:
        status = "opposite direction"
    baseline = (start + end) / 2
    lines = [f"H21: **{status}**. Three-minus-five loss gap: {start:+.5f} at 0%, {end:+.5f} at 25%. "
             f"Change (0% minus 25%): {delta:+.5f} nats/token; {wins}/5 pairs support the prediction.",
             "", f"Frozen predictions vs. a mix-blind constant ({baseline:+.5f} nats/token):"]
    targets = (75, 76, 78, 79, 80)
    comparisons = []
    for number in targets:
        target = question(number)
        pred = start + (end - start) * math.log1p(target["percent"]) / math.log(26)
        line = f"- Round {number}: {pred:+.5f}."
        if number <= AFTER + len(history):
            outcome = history[number - AFTER - 1]["outcome"]
            if "paired_gaps" in outcome and outcome["verdict"] != "learning-limited":
                actual = statistics.mean(outcome["paired_gaps"])
                model_error, constant_error = abs(actual - pred), abs(actual - baseline)
                comparisons.append(model_error < constant_error)
                line += (f" Measured {actual:+.5f}; absolute errors: coverage {model_error:.5f}, "
                         f"constant {constant_error:.5f}.")
            else:
                line += " Unscored."
        lines.append(line)
    if len(history) + AFTER == targets[-1]:
        passed = len(comparisons) == len(targets) and all(comparisons)
        lines += ["", f"Coverage beat the constant on {sum(comparisons)}/{len(targets)} targets "
                  f"({len(comparisons)} scored). Transfer criterion {'met' if passed else 'not met'}."]
    return lines


def measurements(plan: dict, tests: list[dict]) -> list[str]:
    if plan["task"] == "pointer":
        lines = ["Greedy endpoint accuracy (%) on unseen maps:", "",
                 "| Hops | Untied | Looped | Written |", "| ---: | ---: | ---: | ---: |"]
        for k in pointer.HOPS:
            values = [statistics.mean(t["by_hop"][str(k)] for t in tests if t["arm"] == arm) for arm in ARMS]
            lines.append(f"| {k} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
        return lines
    lines = ["Mean training draws per seed (targeted / all hard / fully traversed hard):"]
    for key, arm in plan["arms"].items():
        rows = [t["exposure"] for t in tests if t["arm"] == key]
        hard = statistics.mean(sum(r["cascades"][str(k)] for k in plan["primary_cascades"]) for r in rows)
        active = statistics.mean(sum(r["traversed"].values()) for r in rows)
        lines.append(f"- {arm['config']['loops']} passes: {rows[0]['reserved']:,} / {hard:,.1f} / {active:,.1f}.")
    return lines + compute95.table(plan, tests)
