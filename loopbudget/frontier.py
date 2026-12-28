"""Prospective placement and scale comparisons, after the closed 38-round study."""

from dataclasses import replace

from loopbudget.train import TrainConfig


AFTER = 38
POLICY = "placement-scale-v1"
C95_AFTER = 46
C95_POLICY = "compute95-v1"
C95_PAIRS = {"c95-deep": (3, 5), "c95-control": (1, 2)}
C95_INTERVAL = 4_800
STEPS = {8: 24_000, 12: 30_000, 16: 36_000}
LONGER = {8: 48_000, 12: 42_000, 16: 39_000}
CORE = ("placement", "edges", "pool", "capacity", "exposure", "mix", "storage", "passes")
FOLLOW_UP = ("fixed-rate", "stream", "wider", "wide-placement", "mixed-placement",
             "deep-placement", "pool-placement", "long-placement")
TITLES = {
    "placement": "Late vs. middle reuse",
    "edges": "Whole-stack vs. early reuse",
    "pool": "262,144 vs. 1,048,576 unique training pairs",
    "double-pool": "1,048,576 vs. 2,097,152 unique training pairs",
    "capacity": "Width 128 vs. 192 at equal updates",
    "exposure": "More training draws at fixed model size",
    "mix": "Uniform vs. 25% hard-cascade training",
    "storage": "Four shared vs. eight distinct blocks",
    "passes": "Three vs. five core passes at matched compute",
    "c95-deep": "Compute to 95%: three vs. five middle passes",
    "c95-control": "Compute to 95%: one vs. two middle passes",
    "fixed-rate": "Late vs. middle at one common rate",
    "stream": "1,048,576 training pairs vs. online sampling",
    "wider": "Width 192 vs. 256 at equal updates",
    "largest": "Width 256 vs. 384 at equal updates",
    "wide-placement": "Late vs. middle in a wider model",
    "mixed-placement": "Late vs. middle with hard-cascade training",
    "deep-placement": "Late vs. middle with eight stored blocks",
    "pool-placement": "Late vs. middle on 1,048,576 training pairs",
    "long-placement": "Late vs. middle after more updates",
}
GROW = {"pool": "double-pool", "double-pool": "stream", "capacity": "wider",
        "mix": "mixed-placement", "exposure": "long-placement"}


def next_question(rounds: list[dict], *, c95: bool = False) -> tuple[dict | None, str]:
    done = {(r["question"]["digits"], r["question"]["axis"]): r["outcome"]["verdict"] for r in rounds}
    if len(done) != len(rounds):
        raise ValueError("Duplicate scale comparison")
    if len(rounds) >= 2 and all(r["outcome"]["verdict"] == "cost-limited" for r in rounds[-2:]):
        return None, "Two projected time overruns. Stop for resource review."

    def question(digits: int, axis: str, reason: str) -> tuple[dict, str]:
        layout = "late" if done.get((digits, "placement")) == "reference" else "middle"
        q = {"grid": "scale", "axis": axis, "digits": digits, "batch": 64, "layout": layout}
        if axis == "edges":
            q["paired_with"] = rounds[-1]["round"]
        if axis in C95_PAIRS:
            q["layout"] = "middle"
            if axis == "c95-control":
                q["seed_panel"] = rounds[-1]["round"]
        reference, _ = models(q)
        q["budget"] = reference.budget
        return q, f"{reason} {TITLES[axis]} on {digits} digits."

    if not rounds:
        return question(8, "placement", "Depth helped against width, but sharing alone was mixed. Isolate location.")
    last = rounds[-1]
    n, axis = last["question"]["digits"], last["question"]["axis"]
    verdict = last["outcome"]["verdict"]
    if axis == "placement":
        return question(n, "edges", "Finish the four-layout panel on the same seeds before adapting.")
    if c95:
        for digits in STEPS:
            for contrast in C95_PAIRS:
                if (digits, contrast) not in done:
                    return question(digits, contrast, "Measure carry-chain efficiency at fixed 25% hard sampling.")
        # Resume the pending adaptive decision; timing results are not endpoint-loss evidence.
        return next_question([r for r in rounds if r["question"]["axis"] not in C95_PAIRS])
    if axis == "edges" and done[n, "placement"] in ("ceiling", "learning-limited", "cost-limited"):
        verdict = done[n, "placement"]
    if verdict == "ceiling":
        for digits in STEPS:
            if digits > n and (digits, "placement") not in done:
                return question(digits, "placement", "Both arms saturated. Increase the dependency length.")
    if verdict == "learning-limited":
        for control in ("exposure", "mix", "fixed-rate"):
            if (n, control) not in done:
                return question(n, control, "Learning was unstable. Check data or optimization before scaling up.")
    if verdict == "candidate" and axis in GROW and (n, GROW[axis]) not in done:
        return question(n, GROW[axis], "The intervention reduced loss. Test its next scale or transfer.")
    if (n, axis, verdict) == (8, "wider", "candidate") and (8, "largest") not in done:
        return question(8, "largest", "Width 256 improved loss. Test a larger model at a smaller update budget.")

    # Complete distinct controls before spending the remaining starts on interactions.
    for axes in (CORE, FOLLOW_UP):
        for digits in STEPS:
            for name in axes:
                if (digits, name) in done or name == "edges":
                    continue
                if done.get((digits, "placement")) == "ceiling" and name in ("exposure", "long-placement", "fixed-rate"):
                    continue
                if done.get((digits, "capacity")) in ("learning-limited", "cost-limited") and name in (
                        "wider", "wide-placement"):
                    continue
                if name == "long-placement" and done.get((digits, "exposure")) in ("ceiling", "cost-limited"):
                    continue
                if name == "fixed-rate" and done[digits, "placement"] in ("reference", "candidate"):
                    continue
                return question(digits, name, f"Previous verdict: {verdict}. Move to an unused control.")
    return None, "All eligible placement and scale comparisons examined. Stop for review."


def models(q: dict) -> tuple[TrainConfig, TrainConfig]:
    """Change a single factor within each pair; width and exposure deliberately change FLOPs."""
    digits, axis = q["digits"], q["axis"]
    base = TrainConfig(digits=digits, blocks=4, loops=3, placement=q["layout"], cuda_graph=True,
                       budget=8 * STEPS[digits])
    if axis in C95_PAIRS:
        if q["layout"] != "middle":
            raise ValueError("C95 requires the fixed middle layout")
        left, right = C95_PAIRS[axis]
        base = replace(base, hard_mix=True, record_validation_outcomes=True,
                       evaluations=base.budget // C95_INTERVAL)
        return replace(base, loops=left), replace(base, loops=right)
    if axis == "edges":
        return replace(base, placement="whole", loops=2), replace(base, placement="early")
    if axis == "pool":
        return replace(base, train_pool_size=262_144), replace(base, train_pool_size=1_048_576)
    if axis == "double-pool":
        return replace(base, train_pool_size=1_048_576), replace(base, train_pool_size=2_097_152)
    if axis == "stream":
        return replace(base, train_pool_size=1_048_576), base
    if axis == "exposure":
        return base, replace(base, budget=8 * LONGER[digits])
    if axis == "mix":
        return base, replace(base, hard_mix=True)
    if axis == "storage":
        return base, replace(base, blocks=8, loops=1, placement="whole")
    if axis == "passes":
        return base, replace(base, loops=5)
    if axis == "capacity":
        base = replace(base, budget=192_000)
        return base, replace(base, width=192)
    if axis == "wider":
        base = replace(base, width=192, budget=8 * {8: 24_000, 12: 20_000, 16: 16_000}[digits])
        return base, replace(base, width=256)
    if axis == "largest" and digits == 8:
        base = replace(base, width=256, budget=128_000)
        return base, replace(base, width=384)
    if axis == "wide-placement":
        base = replace(base, width=192, budget=192_000)
    elif axis == "mixed-placement":
        base = replace(base, hard_mix=True)
    elif axis == "deep-placement":
        base = replace(base, blocks=8, budget=16 * {8: 24_000, 12: 20_000, 16: 16_000}[digits])
    elif axis == "pool-placement":
        base = replace(base, train_pool_size=1_048_576)
    elif axis == "long-placement":
        base = replace(base, budget=8 * LONGER[digits])
    elif axis not in ("placement", "fixed-rate"):
        raise ValueError(f"Unknown scale comparison: {axis}")
    return replace(base, placement="late"), replace(base, placement="middle")
