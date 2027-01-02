"""Prospective H26/H27 tests after H22. Forecasts do not use follow-up outcomes."""

import math
import statistics

from loopbudget import looplaw
from loopbudget.train import TrainConfig, training_flops


POLICY = "loop-transfer-v1"
AFTER = 106
# Digits, width and two targets in tenths of a PFLOP. Run the lower budgets first.
LINES = {
    "H": (10, 64, (1, 2)), "I": (14, 64, (1, 3)), "J": (18, 64, (2, 3)),
    "K": (10, 128, (2, 6)), "L": (14, 128, (2, 6)), "M": (18, 128, (2, 4)),
    "N": (10, 256, (4, 8)), "O": (14, 256, (4, 8)),
}
LADDER = tuple((line, targets[i]) for i in range(2) for line, (_, _, targets) in LINES.items())
# H22 fits on Rounds 81-100 and the original H25 logistic coefficients on 81-95.
JOINT = (1.746279185452186, 0.37529154330324765, -0.938558773170242, -0.48513219761997817)
COMPUTE = (1.1370208894325093, 0.25439749482467305)
GATE = (-23.177823722105884, 1.7674132025043892, -1.5573900232753646, -0.3819674327053952)


def nearest(value: float) -> int:
    return min(looplaw.LOOPS, key=lambda n: abs(math.log2(value) - math.log2(n)))


def question(index: int) -> dict:
    line, target = LADDER[index]
    digits, width, _ = LINES[line]
    budget = looplaw.budget(digits, width, target)
    config = TrainConfig(digits=digits, width=width, budget=budget, loops=1)
    c = math.log2(training_flops(config) / 1e15)
    d = math.log2(digits / 8)
    n = math.log2(looplaw.parameters(width) / looplaw.parameters(128))
    raw = 2 ** (JOINT[0] + JOINT[1] * c + JOINT[2] * d + JOINT[3] * n)
    threshold = 2 ** (-(GATE[0] + GATE[2] * d + GATE[3] * n) / GATE[1])
    choice = max((k for k in looplaw.LOOPS if config.steps / k >= 4 * threshold), default=1)
    return {"grid": "loop-law", "study": POLICY, "axis": "isoflop", "line": line,
            "digits": digits, "width": width, "target": target, "budget": budget,
            "loops": list(looplaw.LOOPS), "panel": 200 + index, "batch": 64,
            "forecast": {"raw": raw, "bounded": max(1.0, raw), "compute": 2 ** (COMPUTE[0] + COMPUTE[1] * c),
                         "threshold": threshold, "reserve": choice, "width": 2 if width == 64 else 1}}


def design(q: dict, number: int, *, smoke: bool = False) -> dict:
    plan = looplaw.design(q, number, smoke=smoke)
    start = plan["pilot_seeds"][0]
    plan["pilot_seeds"] = [start, start + 1]
    plan["confirmation_seeds"] = list(range(start + 2, start + 7))
    return plan


def next_question(recent: list[dict]) -> tuple[dict | None, str]:
    if len(recent) >= 2 and all(r["outcome"]["verdict"] == "cost-limited" for r in recent[-2:]):
        return None, "Two projected time overruns. Stop for resource review."
    done = {(r["question"]["line"], r["question"]["target"]) for r in recent}
    retired = {r["question"]["line"] for r in recent if r["outcome"]["verdict"] == "cost-limited"}
    for i, pair in enumerate(LADDER):
        if pair not in done and pair[0] not in retired:
            q = question(i)
            f = q["forecast"]
            return q, (f"Transfer test {i + 1} of {len(LADDER)}: {looplaw.title(q)}. "
                       f"Bounded law {f['bounded']:.2f}, compute only {f['compute']:.2f}, "
                       f"fourfold update reserve {f['reserve']} loops.")
    return None, "Registered transfer tests exhausted. Stop for review."


def scores(entry: dict) -> dict:
    f, result = entry["question"]["forecast"], entry["outcome"]
    loss = {m["loops"]: max(m["test_loss_geomean"], 1e-12) for m in result["means"]}
    winner = min(looplaw.LOOPS, key=loss.__getitem__)
    errors = {key: abs(math.log2(f[key] / result["optimal_loops"])) for key in ("bounded", "compute", "raw")}
    choices = {"reserve": f["reserve"], "width": f["width"],
               "bounded": nearest(f["bounded"]), "compute": nearest(f["compute"]),
               **{f"fixed-{k}": k for k in looplaw.LOOPS}}
    regret = {key: math.log(loss[k] / loss[winner]) for key, k in choices.items()}
    return {"errors": errors, "regret": regret, "winner": winner,
            "learnable": sum(n >= 3 for n in result["learned"]) >= 2}


def forecast(recent: list[dict]) -> list[str]:
    scored = [r for r in recent if "optimal_loops" in r["outcome"]]
    if not scored:
        return ["No scored transfer tests yet."]
    rows = [scores(r) for r in scored]
    learnable = [r for r in rows if r["learnable"]]
    lines = {r["question"]["line"] for r in scored}
    finished = next_question(recent)[0] is None
    enough = len(rows) >= 12 and lines == set(LINES)

    def verdict(eligible: bool, passed: bool) -> str:
        if not finished:
            return "pending"
        if not eligible:
            return "inconclusive"
        return "supported" if passed else "not supported"

    errors = {k: statistics.mean(r["errors"][k] for r in rows) for k in rows[0]["errors"]}
    wins = sum(r["errors"]["bounded"] < r["errors"]["compute"] for r in rows)
    h26 = verdict(enough, wins * 3 >= 2 * len(rows) and errors["bounded"] < errors["compute"])
    report = [f"H26 bounded law: **{h26}**. Closer on {wins}/{len(rows)}; mean absolute log2 error "
              f"{errors['bounded']:.3f} vs. compute {errors['compute']:.3f} (raw joint {errors['raw']:.3f})."]
    better = True
    for label, group in (("All", rows), ("Learnable", learnable)):
        if not group:
            report.append(f"- {label}: no qualifying slices.")
            continue
        means = {k: statistics.mean(r["regret"][k] for r in group) for k in group[0]["regret"]}
        better &= all(means["reserve"] < v for k, v in means.items() if k not in ("reserve", "bounded"))
        report.append(f"- {label} ({len(group)}), mean log loss ratio: " +
                      ", ".join(f"{k} {v:.3f}" for k, v in means.items()) + ".")
    distinct = sum(r["question"]["forecast"]["reserve"] != r["question"]["forecast"]["width"] for r in scored)
    h27 = verdict(enough and len(learnable) >= 6 and distinct >= 3, better)
    report.insert(1, f"H27 fourfold update reserve: **{h27}**. {len(learnable)}/{len(rows)} slices "
                     f"have at least two learnable arms; {distinct} choices differ from width alone. "
                     "Lower log loss ratio is better.")
    return report
