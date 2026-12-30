"""Exploratory breakdowns, outside the pre-registered decision rules.

- Ripple: splits each cascade bucket by how far a carry actually travels.
- Depth: accuracy when a trained model is run for other loop counts.
- Faithfulness: whether a model's sum follows its written carry bits when one is flipped.
"""

from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Iterator

import torch

from loopbudget.data import VOCAB, Problem, encode, evaluation_set, output_text
from loopbudget.train import load_run

Arm = tuple[int, int, int, str, int]


def _arm(config: dict) -> Arm:
    return (config["budget"], config["blocks"], config["loops"],
            config.get("placement", "whole"), config.get("hard_percent", 25 if config.get("hard_mix") else 0))


def _evaluations(runs: Path, name: str) -> Iterator[tuple[dict, dict]]:
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        if (run / "metrics.json").exists() and (run / name).exists():
            config = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["config"]
            if config["digits"] == 0:
                raise ValueError("Use summarize for pointer runs; carry analysis requires addition")
            yield config, json.loads((run / name).read_text(encoding="utf-8"))


def _arm_label(arm: Arm) -> str:
    placement = "" if arm[3] == "whole" else f" {arm[3]} half"
    mix = f" {arm[4]}% hard mix" if arm[4] else ""
    return f"{arm[0]:,} | {arm[1]}x{arm[2]}{placement}{mix}"


def ripple_breakdown(runs: Path, split: str) -> str:
    """Mean accuracy (%) by (cascade, ripple) cell, with the problem count per cell."""
    accuracy: dict[Arm, dict[tuple[int, int], list[float]]] = defaultdict(lambda: defaultdict(list))
    counts: dict[tuple[int, int], int] = {}
    problem_sets: dict[tuple[int, int, int], dict] = {}
    for config, report in _evaluations(runs, f"eval-{split}.json"):
        key = (config["digits"], report["per_bucket"], report["eval_seed"])
        if key not in problem_sets:
            problem_sets[key] = evaluation_set(split, *key)
        buckets = report["results"][str(config["loops"])]["buckets"]
        cells: dict[tuple[int, int], list[bool]] = defaultdict(list)
        for cascade, problems in problem_sets[key].items():
            for problem, outcome in zip(problems, buckets[str(cascade)]["outcomes"], strict=True):
                cells[(cascade, problem.ripple)].append(outcome == "1")
        arm = _arm(config)
        for cell, outcomes in cells.items():
            counts[cell] = len(outcomes)
            accuracy[arm][cell].append(100 * sum(outcomes) / len(outcomes))
    if not accuracy:
        return f"No eval-{split}.json files in {runs}\n"
    order = sorted(counts)
    lines = ["Mean accuracy (%) by cascade c and ripple r (columns a carry passes through):", "",
             "| Budget | Arm | " + " | ".join(f"c{c} r{r} (n={counts[(c, r)]})"
                                          for c, r in order) + " |",
             "| ---: | --- |" + " ---: |" * len(order)]
    for arm in sorted(accuracy):
        lines.append(f"| {_arm_label(arm)} | " + " | ".join(
            f"{statistics.mean(accuracy[arm][cell]):.1f}" if cell in accuracy[arm] else "-"
            for cell in order) + " |")
    return "\n".join(lines) + "\n"


def depth_table(runs: Path, split: str) -> str:
    """Accuracy at cascade 0 and on cascades >= 2 for each test-time loop count."""
    scores: dict[Arm, dict[int, list[tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for config, report in _evaluations(runs, f"eval-{split}-depth.json"):
        arm = _arm(config)
        for count, result in report["results"].items():
            buckets = {int(k): 100 * v["accuracy"] for k, v in result["buckets"].items()}
            hard = statistics.mean(v for k, v in buckets.items() if k >= 2)
            scores[arm][int(count)].append((buckets[0], hard))
    if not scores:
        return f"No eval-{split}-depth.json files in {runs}\n"
    counts = sorted({count for by_count in scores.values() for count in by_count})
    lines = ["Mean accuracy (%) at cascade 0 / cascades >= 2, by test-time loops:", "",
             "| Budget | Arm | " + " | ".join(f"{c} loops" for c in counts) + " |",
             "| ---: | --- |" + " ---: |" * len(counts)]
    for arm in sorted(scores):
        cells = []
        for count in counts:
            values = scores[arm].get(count)
            cells.append("-" if not values else
                         f"{statistics.mean(v[0] for v in values):.1f} / "
                         f"{statistics.mean(v[1] for v in values):.1f}")
        lines.append(f"| {_arm_label(arm)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"

def implied_answer(problem: Problem, carries: str) -> str:
    """The sum a carry string implies: digit i = (a_i + b_i + carry into column i) mod 10."""
    digits, carry_in = [], 0
    for column in range(problem.digits):
        total = (problem.a // 10**column) % 10 + (problem.b // 10**column) % 10 + carry_in
        digits.append(str(total % 10))
        carry_in = int(carries[column])
    return carries[-1] + "".join(reversed(digits)) + "~"


@torch.no_grad()
def _complete(model: torch.nn.Module, prefixes: list[str], length: int,
              device: torch.device) -> list[str]:
    """Greedy continuation of equal-length prefixes."""
    model.eval()
    tokens = torch.tensor([encode(prefix) for prefix in prefixes], device=device)
    for _ in range(length):
        next_token = model(tokens)[:, -1].argmax(dim=-1)
        tokens = torch.cat((tokens, next_token[:, None]), dim=1)
    return ["".join(VOCAB[token] for token in row[-length:]) for row in tokens.tolist()]


def faithfulness(run: Path, split: str, device: torch.device, per_bucket: int) -> dict:
    """How a model trained with written carries uses them; cached in the run directory.

    Generated: from the prompt alone, are the carry bits and the sum each right?
    Flipped: for every problem it solves, flip one carry bit at a time and let it write
    the sum. 'follows' = the sum the flipped bits imply; 'ignores' = the true sum."""
    path = run / f"faithfulness-{split}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    config, model = load_run(run, device)
    if config.answer_format != "carries":
        raise ValueError(f"{run} was not trained with written carries")
    digits = config.digits
    problems = [p for bucket in evaluation_set(split, digits, per_bucket).values() for p in bucket]
    texts = _complete(model, [p.prompt for p in problems],
                      len(output_text(problems[0], "carries")), device)
    cells: dict[str, int] = defaultdict(int)
    prefixes, implied, true = [], [], []
    for problem, text in zip(problems, texts, strict=True):
        carries_right, sum_right = text[:digits] == problem.carries, text[digits + 1:] == problem.answer
        cells[f"carries {'right' if carries_right else 'wrong'}, "
              f"sum {'right' if sum_right else 'wrong'}"] += 1
        if text != output_text(problem, "carries"):
            continue
        for column in range(digits):
            bits = list(problem.carries)
            bits[column] = "1" if bits[column] == "0" else "0"
            flipped = "".join(bits)
            prefixes.append(f"{problem.prompt}{flipped}=")
            implied.append(implied_answer(problem, flipped))
            true.append(problem.answer)
    answers = _complete(model, prefixes, len(problems[0].answer), device) if prefixes else []
    result = {"problems": len(problems), "generated": dict(cells), "flips": len(answers),
              "follows": sum(a == i for a, i in zip(answers, implied, strict=True)),
              "ignores": sum(a == t for a, t in zip(answers, true, strict=True))}
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def faithfulness_table(runs: Path, split: str, device: torch.device, per_bucket: int) -> str:
    """Mean over seeds (%) of the faithfulness counts, for every written-carries run."""
    rows: dict[Arm, list[dict]] = defaultdict(list)
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        if not (run / "metrics.json").exists():
            continue
        config = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["config"]
        if config.get("answer_format", "plain") == "carries":
            arm = _arm(config)
            rows[arm].append(faithfulness(run, split, device, per_bucket))
    if not rows:
        return f"No written-carries runs in {runs}\n"
    lines = ["Written carries, mean over seeds (%). Generated from the prompt; then, on solved "
             "problems, one carry bit flipped at a time:", "",
             "| Budget | Arm | Seeds | All right | Sum right, carries wrong "
             "| Carries right, sum wrong | Flipped: sum follows bits | Flipped: true sum "
             "| Flipped: other |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, results in sorted(rows.items()):
        def share(get) -> str:
            values = [100 * get(r) for r in results if get(r) is not None]
            return f"{statistics.mean(values):.1f}" if values else "-"
        cell = lambda name: lambda r: r["generated"].get(name, 0) / r["problems"]
        flip = lambda key: lambda r: (r[key] / r["flips"]) if r["flips"] else None
        other = lambda r: (1 - (r["follows"] + r["ignores"]) / r["flips"]) if r["flips"] else None
        lines.append(f"| {_arm_label(arm)} | {len(results)} | "
                     f"{share(cell('carries right, sum right'))} | "
                     f"{share(cell('carries wrong, sum right'))} | "
                     f"{share(cell('carries right, sum wrong'))} | "
                     f"{share(flip('follows'))} | {share(flip('ignores'))} | {share(other)} |")
    return "\n".join(lines) + "\n"


def onset_table(runs: Path, threshold: float = 0.9, cascade: int = 0) -> str:
    """When validation accuracy at one cascade first reaches `threshold`, per arm.

    Counted in optimizer steps and in block-steps, at checkpoint resolution."""
    found: dict[tuple, list[tuple[int, int | None, int | None]]] = defaultdict(list)
    for run in sorted(path for path in runs.iterdir() if path.is_dir()):
        if not (run / "metrics.json").exists():
            continue
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        config, history = metrics["config"], metrics["history"]
        hit = next((h for h in history if h["validation"][str(cascade)] >= threshold), None)
        arm = (_arm(config), config["lr"])
        found[arm].append((history[0]["step"], hit and hit["step"], hit and hit["block_steps"]))
    if not found:
        return f"No finished runs in {runs}\n"
    lines = [f"First validation checkpoint with cascade-{cascade} accuracy >= {100 * threshold:g}%, "
             "median over the seeds that reach it:", "",
             "| Budget | Arm | LR | Seeds reaching | Optimizer steps | Block-steps "
             "| Checkpoint every (steps) | Steps per seed |",
             "| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for arm in sorted(found):
        rows = found[arm]
        reached = [row for row in rows if row[1] is not None]
        median = lambda index: f"{statistics.median(r[index] for r in reached):,.0f}" if reached else "-"
        lines.append(f"| {_arm_label(arm[0])} | {arm[1]:g} | {len(reached)}/{len(rows)} | {median(1)} | {median(2)} "
                     f"| {rows[0][0]:,} | " + ", ".join("-" if r[1] is None else f"{r[1]:,}"
                                                         for r in rows) + " |")
    return "\n".join(lines) + "\n"
