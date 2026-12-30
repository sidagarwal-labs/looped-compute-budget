"""Learning-rate selection and the decision rules fixed in docs/protocol*.md."""

from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

THRESHOLD = 5.0  # percentage points
AGREEING_SEEDS = 4
HARD = (2, 3, 4)
REFERENCE, LOOPED, UNIQUE = (2, 1), (2, 3), (6, 1)

# {(budget, blocks, loops, lr): {seed: {cascade: accuracy in percent}}}
Scores = dict[tuple[int, int, int, float], dict[int, dict[int, float]]]


def final_scores(runs: Path, split: str) -> tuple[Scores, list[str]]:
    """Final accuracy of every run in `runs`; a diverged run scores 0 everywhere."""
    scores: Scores = defaultdict(dict)
    failed = []
    settings = set()
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        if (run / "metrics.json").exists():
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            config = metrics["config"]
            if split == "validation":
                buckets = metrics["validation"]["buckets"]
            else:
                report = json.loads((run / f"eval-{split}.json").read_text(encoding="utf-8"))
                buckets = report["results"][str(config["loops"])]["buckets"]
            accuracy = {int(k): 100 * v["accuracy"] for k, v in buckets.items()}
        elif (run / "failed.json").exists():
            config = json.loads((run / "failed.json").read_text(encoding="utf-8"))["config"]
            accuracy = {k: 0.0 for k in range(config["digits"] + 1)}
            failed.append(run.name)
        else:
            continue
        if config["digits"] == 0:
            raise ValueError("Pointer tasks use hop endpoints, not the legacy addition hypotheses")
        settings.add((config["width"], config["heads"], config["digits"],
                      config.get("train_pool_size", 0), config.get("answer_format", "plain"),
                      config.get("cuda_graph", False), config.get("placement", "whole"),
                      config.get("hard_mix", False), config.get("hard_percent")))
        if len(settings) > 1:
            raise ValueError("Legacy arm analysis requires one width/head/digit/pool/format/"
                             "training-mode/placement/data setting; split runs or use the study report")
        key = (config["budget"], config["blocks"], config["loops"], config["lr"])
        scores[key][config["init_seed"]] = accuracy
    return dict(scores), failed


def select_learning_rates(scores: Scores) -> dict[tuple[int, int], float]:
    """Per arm, the rate with the highest macro accuracy; ties go to the lower rate."""
    best: dict[tuple[int, int], tuple[float, float]] = {}
    for (_, blocks, loops, lr), by_seed in scores.items():
        macro = statistics.mean(statistics.mean(acc.values()) for acc in by_seed.values())
        current = best.get((blocks, loops))
        if current is None or macro > current[0] or (macro == current[0] and lr < current[1]):
            best[(blocks, loops)] = (macro, lr)
    return {arm: lr for arm, (_, lr) in sorted(best.items())}


def _rule(differences: list[float]) -> tuple[float, int, bool]:
    mean = statistics.mean(differences)
    agreeing = sum(d > 0 for d in differences)
    return mean, agreeing, mean >= THRESHOLD and agreeing >= AGREEING_SEEDS


def evaluate_hypotheses(scores: Scores) -> dict[int, dict]:
    """H1, H2, H0 and the 6x1 versus 2x3 comparison, separately for each budget."""
    arms: dict[int, dict[tuple[int, int], dict[int, dict[int, float]]]] = defaultdict(dict)
    for (budget, blocks, loops, _), by_seed in scores.items():
        if (blocks, loops) in arms[budget]:
            raise ValueError(f"Several learning rates for {blocks}x{loops} at budget {budget}")
        arms[budget][(blocks, loops)] = by_seed
    results = {}
    for budget, by_arm in sorted(arms.items()):
        reference, looped = by_arm[REFERENCE], by_arm[LOOPED]
        cascades = sorted(next(iter(reference.values())))
        seeds = sorted(set(reference) & set(looped))

        def mean_accuracy(arm: tuple[int, int], cascade: int) -> float:
            return statistics.mean(by_arm[arm][seed][cascade] for seed in by_arm[arm])

        hard = lambda acc: statistics.mean(acc[k] for k in HARD)
        d = [(hard(looped[s]) - hard(reference[s])) - (looped[s][0] - reference[s][0])
             for s in seeds]
        mean_d, agreeing, supported = _rule(d)
        saturated = all(mean_accuracy(arm, k) >= 98 or mean_accuracy(arm, k) <= 2
                        for arm in (REFERENCE, LOOPED) for k in cascades)
        h1 = {"seeds": seeds, "d": d, "mean": mean_d, "agreeing": agreeing,
              "verdict": "uninformative" if saturated
              else "supported" if supported else "not supported"}

        two_block = sorted(loops for blocks, loops in by_arm if blocks == 2)
        best = {k: max(two_block, key=lambda loops: (mean_accuracy((2, loops), k), -loops))
                for k in cascades}
        ordered = [best[k] for k in cascades]
        h2 = {"best_loops": best,
              "verdict": "supported" if ordered == sorted(ordered) and ordered[-1] > ordered[0]
              else "not supported"}

        beaten = []
        for loops in two_block:
            if loops == 1:
                continue
            shared = sorted(set(by_arm[(2, loops)]) & set(reference))
            for k in cascades:
                mean, count, wins = _rule([by_arm[(2, loops)][s][k] - reference[s][k]
                                           for s in shared])
                if wins:
                    beaten.append({"loops": loops, "cascade": k, "mean": mean, "agreeing": count})
        h0 = {"beaten_by": beaten, "verdict": "holds" if not beaten else "rejected"}

        unique = {}
        if UNIQUE in by_arm:
            shared = sorted(set(by_arm[UNIQUE]) & set(looped))
            for k in cascades:
                diffs = [by_arm[UNIQUE][s][k] - looped[s][k] for s in shared]
                mean, count, _ = _rule(diffs)
                unique[k] = {"mean": mean, "agreeing": count, "seeds": len(shared)}
        results[budget] = {"h1": h1, "h2": h2, "h0": h0, "unique_minus_looped": unique,
                           "mean_accuracy": {f"{b}x{l}": {k: mean_accuracy((b, l), k)
                                                          for k in cascades}
                                             for b, l in sorted(by_arm)}}
    return results


def arm_scores(scores: Scores, budget: int, blocks: int, loops: int) -> dict[int, dict[int, float]]:
    """One arm's per-seed accuracy at one budget; it must have exactly one learning rate."""
    matches = [by_seed for (b, bl, lo, _), by_seed in scores.items()
               if (b, bl, lo) == (budget, blocks, loops)]
    if len(matches) != 1:
        raise ValueError(f"Expected one learning rate for {blocks}x{loops} at budget {budget}, "
                         f"found {len(matches)}")
    return matches[0]


def compare_arms(candidate: dict[int, dict[int, float]],
                 baseline: dict[int, dict[int, float]],
                 cascades: tuple[int, ...] = HARD) -> dict:
    """Candidate minus baseline on hard cascades, paired by seed (docs/protocol-3.md).

    Supported if the mean gap is >= THRESHOLD points and positive in >= AGREEING_SEEDS
    seeds; 'baseline better' under the mirrored rule; uninformative if both arms'
    seed-mean accuracy is >= 98% or <= 2% everywhere. `cascades` sets which cascade
    lengths count as hard (protocol-6 uses 2 and 3)."""
    seeds = sorted(set(candidate) & set(baseline))
    if not seeds:
        raise ValueError("The two arms share no seeds")
    hard = lambda acc: statistics.mean(acc[k] for k in cascades)
    gaps = [hard(candidate[s]) - hard(baseline[s]) for s in seeds]
    mean, agreeing, supported = _rule(gaps)
    opposite = _rule([-gap for gap in gaps])[2]
    cascades = sorted(baseline[seeds[0]])
    means = {name: {k: statistics.mean(arm[s][k] for s in seeds) for k in cascades}
             for name, arm in (("candidate", candidate), ("baseline", baseline))}
    saturated = all(v >= 98 or v <= 2 for by_cascade in means.values()
                    for v in by_cascade.values())
    return {"seeds": seeds, "gaps": gaps, "mean": mean, "agreeing": agreeing,
            "easy_gap": statistics.mean(candidate[s][0] - baseline[s][0] for s in seeds),
            "mean_accuracy": means,
            "verdict": "uninformative" if saturated else "supported" if supported
            else "baseline better" if opposite else "not supported"}


def best_loops(by_loops: dict[int, dict[int, dict[int, float]]],
               cascades: tuple[int, ...]) -> int:
    """Loop count with the highest seed-mean accuracy over `cascades`; ties go to fewer loops.

    `by_loops` is {loops: {seed: {cascade: accuracy}}} at one block count and budget."""
    def score(loops: int) -> float:
        return statistics.mean(statistics.mean(acc[k] for k in cascades)
                               for acc in by_loops[loops].values())
    return max(sorted(by_loops), key=lambda loops: (score(loops), -loops))


def report(results: dict[int, dict], failed: list[str]) -> str:
    """Markdown summary of the decision rules."""
    lines = ["| Budget | H1: mean D | Seeds with D > 0 | H1 | Best loops by cascade | H2 | H0 |",
             "| ---: | ---: | ---: | --- | --- | --- | --- |"]
    for budget, r in results.items():
        h1, h2, h0 = r["h1"], r["h2"], r["h0"]
        best = ", ".join(f"{k}: {v}" for k, v in h2["best_loops"].items())
        lines.append(f"| {budget:,} | {h1['mean']:+.1f} | {h1['agreeing']}/{len(h1['seeds'])} "
                     f"| {h1['verdict']} | {best} | {h2['verdict']} | {h0['verdict']} |")
    for budget, r in results.items():
        lines += ["", f"### Budget {budget:,}", "",
                  "Mean accuracy (%) by cascade length:", "",
                  "| Arm | " + " | ".join(f"cascade {k}" for k in r["h2"]["best_loops"]) + " |",
                  "| --- |" + " ---: |" * len(r["h2"]["best_loops"])]
        for arm, by_cascade in r["mean_accuracy"].items():
            lines.append(f"| {arm} | " + " | ".join(f"{v:.1f}" for v in by_cascade.values()) + " |")
        lines += ["", "H1 per seed, D (points): " + ", ".join(
            f"seed {s}: {d:+.1f}" for s, d in zip(r["h1"]["seeds"], r["h1"]["d"]))]
        for item in r["h0"]["beaten_by"]:
            lines.append(f"- H0 counterexample: 2x{item['loops']} beats 2x1 at cascade "
                         f"{item['cascade']} by {item['mean']:+.1f} points "
                         f"({item['agreeing']} seeds agree).")
        if r["unique_minus_looped"]:
            lines.append("- Exploratory, 6x1 minus 2x3 (points): " + ", ".join(
                f"cascade {k}: {v['mean']:+.1f} ({v['agreeing']}/{v['seeds']} seeds > 0)"
                for k, v in r["unique_minus_looped"].items()))
    if failed:
        lines += ["", "Diverged runs, scored 0: " + ", ".join(failed)]
    return "\n".join(lines) + "\n"


SLOPE_BAND = 0.3  # docs/protocol-4.md
T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262}

# {(blocks, loops, lr): {seed: first optimizer step at the threshold, None if never}}
Onsets = dict[tuple[int, int, float], dict[int, int | None]]


def onset_steps(runs: Path, threshold: float = 0.9, cascade: int = 0) -> Onsets:
    """First validation checkpoint where accuracy on one cascade reaches `threshold`.

    None if no checkpoint does; a diverged run counts as never reaching it."""
    found: Onsets = defaultdict(dict)
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        if (run / "metrics.json").exists():
            metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            config = metrics["config"]
            hit = next((h["step"] for h in metrics["history"]
                        if h["validation"][str(cascade)] >= threshold), None)
        elif (run / "failed.json").exists():
            config, hit = json.loads((run / "failed.json").read_text(encoding="utf-8"))["config"], None
        else:
            continue
        found[(config["blocks"], config["loops"], config["lr"])][config["init_seed"]] = hit
    return dict(found)


def _slope(x: list[float], y: list[float]) -> float:
    mx, my = statistics.mean(x), statistics.mean(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)


def loop_slope(onsets: dict[int, dict[int, int | None]], censor: int) -> dict:
    """Slope b of log(onset step) on log(loops), fitted per seed (docs/protocol-4.md).

    `onsets` is {loops: {seed: step or None}} at one block count and learning rate. A run
    that never reaches the threshold counts as `censor` steps. b = 0: loops do not change the
    optimizer steps needed (block-steps grow as loops); b = -1: loops replace steps one for
    one (block-steps constant). H6 is supported if the 95% t-interval of the mean slope lies
    above -SLOPE_BAND and rejected if it lies below SLOPE_BAND - 1. Censoring at the fewest
    loops would bias b upwards, so it rules out 'supported'."""
    loops = sorted(onsets)
    if len(loops) < 2:
        raise ValueError("Need at least two loop counts")
    seeds = sorted(set.intersection(*(set(onsets[count]) for count in loops)))
    if len(seeds) < 2:
        raise ValueError("Need at least two seeds shared by every loop count")
    x = [math.log(count) for count in loops]
    slopes = [_slope(x, [math.log(onsets[count][s] or censor) for count in loops])
              for s in seeds]
    mean = statistics.mean(slopes)
    half = T_975[min(len(seeds) - 1, max(T_975))] * statistics.stdev(slopes) / math.sqrt(len(seeds))
    low, high = mean - half, mean + half
    censored = {count: sum(onsets[count][s] is None for s in seeds) for count in loops}
    if low > -SLOPE_BAND and not censored[loops[0]]:
        verdict = "supported"
    elif high < SLOPE_BAND - 1:
        verdict = "rejected"
    else:
        verdict = "inconclusive"
    shape = ("step-invariant" if -SLOPE_BAND <= low and high <= SLOPE_BAND
             else "compute-invariant" if -1 - SLOPE_BAND <= low and high <= SLOPE_BAND - 1
             else "slower per step" if low > SLOPE_BAND else "between bands")
    return {"loops": loops, "seeds": seeds, "slopes": slopes, "mean": mean, "low": low,
            "high": high, "censored": censored, "verdict": verdict, "shape": shape}


def select_onset_rates(onsets: Onsets, censor: int) -> dict[tuple[int, int], float]:
    """Per arm, the learning rate with the lowest median onset over seeds (docs/protocol-5.md).

    A run that never reaches the threshold counts as `censor` steps. Ties go to the lower
    mean onset, then to the lower rate."""
    best: dict[tuple[int, int], tuple[float, float, float]] = {}
    for (blocks, loops, lr), by_seed in onsets.items():
        values = [censor if v is None else v for v in by_seed.values()]
        key = (statistics.median(values), statistics.mean(values), lr)
        if (blocks, loops) not in best or key < best[(blocks, loops)]:
            best[(blocks, loops)] = key
    return {arm: key[2] for arm, key in sorted(best.items())}
