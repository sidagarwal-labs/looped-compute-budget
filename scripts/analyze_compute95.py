"""Replay historical C95 from the published counts. --collect needs the original local runs."""

import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loopbudget import compute95  # noqa: E402
from loopbudget.train import TrainConfig, training_flops  # noqa: E402
from run_campaign import read, trial_directory  # noqa: E402
from run_experiment_10 import read_record, write_rows  # noqa: E402
from run_experiment_11 import sha256  # noqa: E402
from run_experiment_12 import run_config, run_directory  # noqa: E402


OUTPUT = ROOT / "results" / "scaling" / "compute95.csv"


def collect() -> list[dict]:
    rows = []

    def add(study: str, config: TrainConfig, run: Path, source: dict, digest: str) -> None:
        if sha256(run / "metrics.json") != digest:
            raise ValueError(f"Changed training history: {run.name}")
        record = read_record(run, config, source)
        for key, result in compute95.profile(config, record).items():
            blocks = result["cascade_first"]
            counts = [round(h["validation"][key] * config.eval_per_bucket) for h in record["history"]]
            rows.append({"study": study, "digits": config.digits, "loops": config.loops,
                         "seed": config.init_seed, "lr": config.lr, "hard_mix": config.hard_mix,
                         "depth": config.applications, "budget": config.budget,
                         "budget_flops": int(training_flops(config)), "cascade": int(key),
                         "n": config.eval_per_bucket, "correct_by_checkpoint": " ".join(map(str, counts)),
                         "first_block_steps": blocks, "repeat_block_steps": result["cascade_repeat"],
                         "first_updates": blocks // config.applications if blocks else None,
                         "first_flops": int(training_flops(config) * blocks / config.budget) if blocks else None})

    folder = ROOT / "results" / "experiment-12"
    plan = read(folder / "plan.json")
    design = plan["design"]
    for cell in design["cells"]:
        if cell["id"].startswith("high-loops-"):
            study = "uniform-grid"
        elif cell["id"] in ("baseline", "digits-12", "digits-16"):
            study = "uniform-length"
        else:
            continue
        stage = cell["stage"]
        evidence = read(folder / f"complete-{stage}.json")
        rate = read(folder / f"rates-{stage}.json")[cell["id"]]["lr"]
        for seed in design["confirmation_seeds"]:
            config = run_config(cell, rate, seed)
            run = run_directory(ROOT, design, config)
            add(study, config, run, plan["source"], evidence[(run / "metrics.json").relative_to(ROOT).as_posix()])

    folder = ROOT / "results" / "campaign" / "round-44"
    plan, complete = read(folder / "plan.json"), read(folder / "complete.json")
    if sha256(folder / "plan.json") != complete["plan_sha256"]:
        raise ValueError("Changed hard-mix plan")
    for row in complete["tests"]:
        if row["arm"] == "candidate":
            config = run_config(plan["design"]["arms"]["candidate"], row["lr"], row["seed"])
            run = trial_directory(ROOT, "campaign-44-candidate", plan["design"], config, False)
            add("hard-mix", config, run, plan["source"], row["record_sha256"])
    return rows


def replay() -> None:
    groups = {}
    with OUTPUT.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            budget = int(row["budget"])
            counts = [int(v) for v in row["correct_by_checkpoint"].split()]
            if len(counts) != 10 or budget % 10:
                raise ValueError("Expected ten checkpoints on the original block-step grid")
            grid = [i * budget // 10 for i in range(1, 11)]
            first, repeat = compute95.crossings(grid, counts, int(row["n"]))
            expected = [first, repeat, first // int(row["depth"]) if first else None,
                        first * int(row["budget_flops"]) // budget if first else None]
            if expected != [int(row[k]) if row[k] else None for k in
                            ("first_block_steps", "repeat_block_steps", "first_updates", "first_flops")]:
                raise ValueError("Historical crossing or compute does not reproduce")
            group = (row["study"], int(row["digits"]), int(row["loops"]), int(row["cascade"]))
            hits = groups.setdefault(group, {})
            if row["seed"] in hits:
                raise ValueError("Duplicate historical seed")
            hits[row["seed"]] = first
    print("Study, digits, passes, possible cascade, first hits, median block-steps")
    for group, hits in sorted(groups.items()):
        median = compute95.median_hit(list(hits.values()))
        print(*group, f"{sum(v is not None for v in hits.values())}/5", median or "not reached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        write_rows(OUTPUT, collect())
    replay()
