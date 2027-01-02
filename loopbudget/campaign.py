"""Pre-registered transitions for the local width, depth and recurrence campaign."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import statistics

import torch

from loopbudget import coverage, frontier, looplaw, transferlaw
from loopbudget.model import LoopedTransformer
from loopbudget.train import TrainConfig, training_flops


# The campaign is entirely in Eastern Standard Time. Expired slots never accumulate.
START = datetime(2026, 12, 16, 5, tzinfo=timezone.utc)
END = datetime(2027, 1, 5, 22, tzinfo=timezone.utc)
SLOT = timedelta(hours=12)
WINDOW = timedelta(hours=4)
MAX_ROUNDS = 42
BUDGETS = (96_000, 144_000, 192_000, 240_000, 288_000, 336_000, 384_000)
DECISIVE = ("reference", "candidate")
REVIEWED_ROUNDS = 5
FACTORY_LINES = tuple((axis, digits) for digits in (8, 12) for axis in ("width", "layers", "loops"))


def limits(law: bool = False) -> tuple[datetime, timedelta, int]:
    """End, job window and start allowance; the loop-law phase has its own registered values."""
    return (looplaw.END, looplaw.WINDOW, looplaw.MAX_STARTS) if law else (END, WINDOW, MAX_ROUNDS)


def slot(now: datetime, *, law: bool = False) -> datetime | None:
    """Latest midnight or noon Eastern slot, allowing the full runtime before expiry."""
    end, window, _ = limits(law)
    if now < START or now + window > end:
        return None
    return START + ((now - START) // SLOT) * SLOT


def round_folders(folder: Path) -> list[Path]:
    """Numeric order, so round-100 follows round-99."""
    return sorted(folder.glob("round-*"), key=lambda path: (len(path.name), path.name))


def starts(history: list[dict]) -> int:
    return len(history) + sum(r.get("extra_starts", 0) for r in history)


def window_files(root: Path, number: int) -> tuple[Path, Path]:
    runs = root / "runs"
    return runs / f"window-{number:02}-pending.json", runs / f"window-{number:02}-used.json"


def trial_reserve(arm: str, flops: float, rows: list[dict]) -> int:
    """Use only timings, never scores. The first trial uses the 12-digit calibration."""
    seconds = max((r["wall_seconds"] for r in rows if r["arm"] == arm), default=800 * flops / 1e15)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Invalid trial time estimate")
    return math.ceil(2 * seconds + 30)


def factory_question(rounds: list[dict]) -> tuple[dict | None, str]:
    """Only the new grid counts toward the stop for a particular contrast and task length."""
    index, budget = 0, 288_000
    reason = ("Round 3 favored shared depth, but both rates were at the bottom of their grids. "
              "Check the prediction with lower rate options and fresh seeds.")
    if rounds:
        last = rounds[-1]
        q, verdict = last["question"], last["outcome"]["verdict"]
        key = q["axis"], q["digits"]
        index = FACTORY_LINES.index(key)
        line = [r for r in rounds if (r["question"]["axis"], r["question"]["digits"]) == key]
        used = {r["question"]["budget"] for r in line}
        remaining = [b for b in BUDGETS if b not in used]
        shared_four = "candidate" if q["axis"] == "loops" else "reference"
        lower = verdict in ("ceiling", shared_four)
        preferred = [b for b in remaining if (b < q["budget"] if lower else b > q["budget"])]
        if len(line) >= 2 and all(r["outcome"]["verdict"] not in DECISIVE for r in line[-2:]):
            stop = "two consecutive non-decisions"
        elif not remaining:
            stop = "all registered budgets examined"
        elif not preferred and verdict in ("ceiling", "learning-limited"):
            stop = "no unused budget in the informative direction"
        else:
            stop = None
        if stop:
            index += 1
            reason = f"Retire {key[0]} at {key[1]} digits: {stop}."
            if index == len(FACTORY_LINES):
                return None, reason + " No registered research lines remain. Stop for review."
            reason += " Start the next independent comparison at 288,000 block-steps."
        else:
            budget = min(preferred or remaining, key=lambda b: abs(b - q["budget"]))
            reason = (f"Previous verdict: {verdict}. Test whether four shared passes win at "
                      f"{budget:,} block-steps, the next unused budget.")

    axis, digits = FACTORY_LINES[index]
    question = {"axis": axis, "digits": digits, "budget": budget, "batch": 64, "grid": "lower"}
    if axis != "loops":
        question["loops"] = 4
    if axis == "width":
        question["untied"] = False
    return question, reason


def next_question(origin: dict, history: list[dict], *, agenda: bool = False,
                  scale: bool = False, c95: bool = False, transfer: bool = False,
                  law: bool = False, followup: bool = False) -> tuple[dict | None, str]:
    """Choose exactly one comparison from verified outcomes, never from interim leaders."""
    if followup:
        if not (law and scale and c95 and transfer) or len(history) < transferlaw.AFTER:
            raise ValueError("Transfer tests require the closed loop-law study")
        if starts(history[looplaw.AFTER:]) >= looplaw.MAX_STARTS:
            return None, "Registered loop-law start limit reached. Stop for review."
        return transferlaw.next_question(history[transferlaw.AFTER:])
    if law:
        if not (scale and c95 and transfer):
            raise ValueError("The loop-law study requires the coverage registration")
        return looplaw.next_question(history)
    if scale and len(history) < frontier.AFTER:
        raise ValueError("Scale policy requires the closed 38-round study")
    current = history[frontier.AFTER:] if scale else history
    if starts(current) >= MAX_ROUNDS:
        return None, "Registered campaign limit reached. Stop for review."
    if transfer:
        if not scale or not c95:
            raise ValueError("Coverage requires the scale and C95 registrations")
        return coverage.next_question(history)
    if scale:
        return frontier.next_question(current, c95=c95)
    if (history and "slot" in history[-1] and not history[-1].get("continuous")
            and datetime.fromisoformat(history[-1]["slot"]) + SLOT + WINDOW > END):
        return None, "Last eligible campaign slot completed. Stop for review."
    if history and history[-1]["outcome"]["verdict"] == "time limit":
        return None, "Pilot timing projects more than four hours. Stop for resource review."
    if agenda:
        if len(history) < REVIEWED_ROUNDS:
            raise ValueError("Factory agenda requires the completed five-round review")
        return factory_question(history[REVIEWED_ROUNDS:])
    if len(history) >= 2 and all(r["outcome"]["verdict"] not in DECISIVE for r in history[-2:]):
        return None, "Two consecutive comparisons without a reliable decision. Stop for review."
    if not history and origin["batch"] != 64:
        return ({"axis": "transfer", "digits": 12, "budget": 192_000, "batch": origin["batch"]},
                "Experiment 13 qualified a faster batch. Check transfer to 12 digits before using it.")

    batch = 64
    transfer = bool(history) and history[0]["question"]["axis"] == "transfer"
    if transfer and history[0]["outcome"]["verdict"] == "candidate":
        batch = origin["batch"]
    loops = [r for r in history if r["question"]["axis"] == "loops"]
    if not loops:
        forecast = origin["loop_verdict"]
        budget = {"candidate": 240_000, "reference": 336_000}.get(forecast, 288_000)
        reason = ("Four loops won at 768k; test whether the gain survives a smaller budget."
                  if forecast == "candidate" else "Two loops won at 768k; probe the upper part of the new range."
                  if forecast == "reference" else "No clear 768k winner; probe an untested intermediate budget.")
        if transfer:
            reason = (f"Batch {batch} transferred. " if batch != 64 else "No verified transfer; keep batch 64. ") + reason
        return ({"axis": "loops", "digits": 8, "budget": budget, "batch": batch}, reason)

    last = history[-1]
    q, verdict = last["question"], last["outcome"]["verdict"]
    if verdict not in ("learning-limited", "ceiling"):
        if q["axis"] == "loops":
            count = 4 if verdict == "candidate" else 2
            why = "No clear winner; retain the two-loop control." if verdict == "inconclusive" else f"{count} loops won."
            return ({**q, "axis": "layers", "loops": count},
                    f"{why} Compare tied and untied layers at the same applied depth and updates.")
        if q["axis"] == "layers":
            untied = verdict == "candidate"
            why = "Untied layers won." if untied else "No demonstrated benefit from untying; retain shared layers."
            return ({**q, "axis": "width", "untied": untied},
                    f"{why} Compare this model with a wider two-layer model at similar compute.")

    used = {(r["question"]["digits"], r["question"]["budget"]) for r in loops}
    lower = verdict == "ceiling" or (verdict != "learning-limited"
                                     and loops[-1]["outcome"]["verdict"] == "candidate")
    lengths = [q["digits"], 12 if q["digits"] == 8 else 8]
    width_won = q["axis"] == "width" and verdict == "candidate"
    if width_won or (verdict == "ceiling" and q["digits"] == 8):
        lengths.reverse()
    for digits in lengths:
        remaining = [b for b in BUDGETS if (digits, b) not in used]
        if not remaining:
            continue
        target = q["budget"]
        direction = [b for b in remaining if (b < target if lower else b > target)]
        budget = min(direction or remaining, key=lambda b: abs(b - target))
        cause = ("Width won; prioritize transfer to the other length" if width_won else
                 "Learning was limited" if verdict == "learning-limited" else
                 "Accuracy saturated" if verdict == "ceiling" else
                 "Four loops won" if lower else "Four loops did not clearly win")
        return ({"axis": "loops", "digits": digits, "budget": budget, "batch": batch},
                f"{cause}. Probe the next unused loop comparison at {digits} digits and {budget:,} block-steps.")
    return None, "All registered task and budget pairs were examined. Stop for review."


def _models(question: dict) -> tuple[TrainConfig, TrainConfig]:
    axis = question["axis"]
    batch = 64 if axis == "transfer" else question["batch"]
    loops = question.get("loops", 2)
    if question.get("grid") == "scale":
        base, candidate = frontier.models(question)
        if base.budget != question["budget"] or batch != base.batch_size:
            raise ValueError("Scale question disagrees with the reference budget or batch")
        return base, candidate
    base = TrainConfig(digits=question["digits"], loops=loops, batch_size=batch,
                       budget=question["budget"] * 64 // batch, cuda_graph=True)
    if axis == "loops":
        candidate = replace(base, loops=4)
    elif axis == "layers":
        candidate = replace(base, blocks=2 * loops, loops=1)
    elif axis == "width":
        if question["untied"]:
            base = replace(base, blocks=2 * loops, loops=1)
        candidate = replace(base, width=180 if loops == 2 else 256, blocks=2, loops=1, budget=2 * base.steps)
    elif axis == "transfer":
        candidate = replace(base, batch_size=question["batch"], budget=base.budget * 64 // question["batch"])
    else:
        raise ValueError(f"Unknown comparison: {axis}")
    return base, candidate


def design(question: dict, number: int, *, smoke: bool = False) -> dict:
    """Freeze both arms, including the actual layer order for placement studies."""
    if question.get("grid") == "coverage":
        return coverage.design(question, number, smoke=smoke)
    if question.get("grid") == "loop-law":
        if question.get("study") == transferlaw.POLICY:
            return transferlaw.design(question, number, smoke=smoke)
        return looplaw.design(question, number, smoke=smoke)
    base, candidate = _models(question)
    axis = question["axis"]
    scale = question.get("grid") == "scale"
    c95 = scale and axis in frontier.C95_PAIRS
    matched = axis not in ("capacity", "wider", "largest", "exposure")
    if matched and abs(training_flops(candidate) / training_flops(base) - 1) > 0.025:
        raise ValueError("Unmatched compute in architecture comparison")

    arms = {}
    for name, config in (("reference", base), ("candidate", candidate)):
        larger = config.width > 128 or config.blocks > 2
        if scale:
            rates = [0.0001, 0.0003] if config.width > 128 else [0.0003, 0.001]
            if axis == "fixed-rate":
                rates = [0.0003]
            elif c95:
                rates = [0.001]
        elif question.get("grid") == "lower":
            rates = [0.0001, 0.0003] if larger else [0.0003, 0.001]
        else:
            rates = [0.003] if axis == "transfer" else [0.0003, 0.001] if larger else [0.001, 0.003]
        if smoke:
            smoke_width = config.width // 8 if scale else (16 if config.width == 128 else 32)
            smoke_budget = (config.budget // 1000 if scale else 32 * config.applications)
            config = replace(config, width=smoke_width, heads=2,
                             digits=config.digits if c95 else 3, evaluations=2,
                             eval_per_bucket=24 if c95 else 3, cuda_graph=False,
                             batch_size=8 if axis == "transfer" and name == "candidate" else 4,
                             train_pool_size=config.train_pool_size // 32_768,
                             budget=smoke_budget)
        with torch.device("meta"):
            model = LoopedTransformer(config.width, config.heads, config.blocks, config.loops, config.placement)
        arms[name] = {"config": config.as_dict(), "rates": rates, "steps": config.steps,
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "draws": config.steps * config.batch_size, "flops": training_flops(config)}
        if scale:
            arms[name]["block_order"] = list(model.order)
    panel = question.get("seed_panel", question.get("paired_with", number)) if scale else number
    start = 10_000 + panel * 10
    return {"smoke": smoke, "arms": arms, "pilot_seeds": [start, start + 1],
            "confirmation_seeds": list(range(start + 2, start + 7)),
            "test_seed": 30_000_000 + panel, "test_per_bucket": 4 if smoke else 400,
            **({"selection_metric": "validation_loss", "matched_flops": matched} if scale else {}),
            **({"compute95": True} if c95 else {}),
            "primary_cascades": list(range(2, 3 if smoke and not c95 else question["digits"]))}


def select(plan: dict, pilots: list[dict]) -> dict:
    """Tune on validation only; stop before confirmation for obvious floors or ceilings."""
    law = plan.get("policy") == looplaw.POLICY
    selected = {}
    winners = []
    for name, arm in plan["arms"].items():
        grid = {}
        for rate in arm["rates"]:
            rows = [r for r in pilots if r["arm"] == name and r["lr"] == rate]
            if sorted(r["seed"] for r in rows) != plan["pilot_seeds"]:
                raise ValueError("Incomplete or duplicate pilot evidence")
            grid[rate] = rows
        if law:
            # Loss is the measurement, so floors and ceilings never skip; a diverged pilot loses its rate.
            grid = {lr: rows for lr, rows in grid.items() if not any(r.get("diverged") for r in rows)}
            if not grid:
                selected[name] = None
                continue
        if plan.get("selection_metric") == "validation_loss":
            rate = min(grid, key=lambda lr: (statistics.mean(r["validation_loss"] for r in grid[lr]), lr))
        else:
            rate = min(grid, key=lambda lr: (-statistics.mean(r["validation_hard"] for r in grid[lr]), lr))
        selected[name] = rate
        winners.append(grid[rate])
    if law:
        if None in selected.values():
            return {"rates": selected, "skip": "diverged"}
        projected = sum(r["wall_seconds"] for r in pilots) + len(plan["confirmation_seeds"]) * sum(
            statistics.mean(r["wall_seconds"] for r in arm) for arm in winners)
        skip = "cost-limited" if projected > 0.75 * looplaw.WINDOW.total_seconds() else None
        return {"rates": selected, "skip": None if plan["smoke"] else skip}
    skip = None
    easy = "validation_one_hop" if plan.get("task") == "pointer" else "validation_c0"
    if any(all(r[easy] < 90 for r in arm) for arm in winners):
        skip = "learning-limited"
    elif (not plan.get("compute95") and plan.get("policy") != coverage.POLICY
          and all(r["validation_hard"] >= 99 for arm in winners for r in arm)):
        skip = "ceiling"
    projected = sum(r["wall_seconds"] for r in pilots) + len(plan["confirmation_seeds"]) * sum(
        statistics.mean(r["wall_seconds"] for r in arm) for arm in winners)
    if plan.get("selection_metric") == "validation_loss" and projected > 0.75 * WINDOW.total_seconds():
        skip = "cost-limited"
    elif projected > WINDOW.total_seconds():
        skip = "time limit"
    return {"rates": selected, "skip": None if plan["smoke"] else skip}
