"""Exploratory, post hoc: how do written-carry models use their carry bits?

Experiment 3's faithfulness check found that after one carry bit is flipped, the written sum
matches neither the true sum nor the sum the flipped bits imply column by column. Examples from
one run suggested this rule, with w the written carry bits (w[i] = carry out of column i, w[-1] = 0):

    digit i = clamp(a_i + b_i + w[i-1] - 10 * w[i], 0, 9),  leading digit = w[3]

This script scores that rule on every flip of every carries run (test split, 400 problems per
cascade, as in Experiment 3) and writes results/experiment-3/carry-rule.md. Usage, from the
repository root:

    .\\.venv\\Scripts\\python.exe scripts\\carry_rule.py
"""

from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.data import Problem  # noqa: E402
from loopbudget.explore import _complete, implied_answer  # noqa: E402
from loopbudget.train import evaluation_set, find_runs, load_run, resolve_device  # noqa: E402

PER_BUCKET = 400
SOURCES = [("seen", ROOT / "runs" / "exp3" / "carries"),
           ("unseen", ROOT / "runs" / "exp3" / "carries-c1")]
OUTPUT = ROOT / "results" / "experiment-3" / "carry-rule.md"


def clamp_answer(problem: Problem, carries: str) -> str:
    """Each digit from the carry into and out of its column, clipped to 0-9."""
    digits = []
    for column in range(problem.digits):
        carry_in = int(carries[column - 1]) if column else 0
        value = ((problem.a // 10**column) % 10 + (problem.b // 10**column) % 10 + carry_in
                 - 10 * int(carries[column]))
        digits.append(str(min(9, max(0, value))))
    return carries[-1] + "".join(reversed(digits)) + "~"


def score(run: Path, device) -> dict:
    config, model = load_run(run, device)
    problems = [p for bucket in evaluation_set("test", config.digits, PER_BUCKET).values()
                for p in bucket]
    prefixes, expected = [], {"clamp": [], "implied": [], "true": []}
    for problem in problems:
        for column in range(config.digits):
            bits = list(problem.carries)
            bits[column] = "1" if bits[column] == "0" else "0"
            flipped = "".join(bits)
            prefixes.append(f"{problem.prompt}{flipped}=")
            expected["clamp"].append(clamp_answer(problem, flipped))
            expected["implied"].append(implied_answer(problem, flipped))
            expected["true"].append(problem.answer)
    answers = _complete(model, prefixes, len(problems[0].answer), device)
    result = {"flips": len(answers)}
    for name, targets in expected.items():
        result[name] = 100 * sum(a == t for a, t in zip(answers, targets, strict=True)) / len(answers)
    return result


def main() -> None:
    device = resolve_device("cuda")
    lines = ["# Exploratory: how written-carry models use their carry bits", "",
             "Post hoc (scripts/carry_rule.py). Every test problem (400 per cascade), each of the 4 "
             "carry bits flipped in turn, then the model writes the sum greedily. Share of flips "
             "(%) where the whole sum equals:", "",
             "- **clamp rule**: digit i = clamp(a_i + b_i + w[i-1] - 10 w[i], 0, 9), leading digit "
             "w[3], with w the flipped carry bits;",
             "- **implied**: digit i = (a_i + b_i + w[i-1]) mod 10, leading digit w[3] "
             "(Experiment 3's 'follows');",
             "- **true**: the correct sum (the model ignored the flip).", "",
             "The rule was read off examples from the seen, 48,000, seed 1 run; the other runs "
             "check it.", "",
             "| Regime | Run | Flips | Clamp rule | Implied | True |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    summary = []
    for regime, source in SOURCES:
        for run in find_runs(source):
            result = score(run, device)
            summary.append(result["clamp"])
            lines.append(f"| {regime} | {run.name} | {result['flips']:,} | {result['clamp']:.1f} | "
                         f"{result['implied']:.1f} | {result['true']:.1f} |")
            print(lines[-1], flush=True)
    lines += ["", f"Clamp rule over {len(summary)} runs: mean {statistics.mean(summary):.1f}%, "
              f"min {min(summary):.1f}%."]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
