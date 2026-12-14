"""Preview one full-budget validation run per Experiment 12 cell, without tuning or test scoring.

By default, read only matching selection records from the registered study. Use --train
for a standalone screen on an idle GPU; its outputs never enter the registered study.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import sys

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget.train import (TrainConfig, environment, resolve_device, sweep,  # noqa: E402
                              timestamped_log)
from run_experiment_10 import (freeze, read_record, study_lock, validation_score,  # noqa: E402
                               verify_source, write_rows)
from run_experiment_12 import run_config, run_directory  # noqa: E402

RATE = 0.001


def screen_configs(design: dict) -> dict[str, TrainConfig]:
    seed = design["selection_seeds"][0]
    configs = {}
    for cell in design["cells"]:
        if RATE not in cell["grid"]:
            raise ValueError(f"{cell['id']} does not include the screen rate {RATE}")
        configs[cell["id"]] = run_config(cell, RATE, seed)
    return configs


def validation_row(name: str, config: TrainConfig, run: Path, source: dict, design: dict) -> dict:
    record = read_record(run, config, source)
    accuracy = validation_score(record, config)
    return {"cell": name, "seed": config.init_seed, "lr": config.lr,
            "status": "diverged" if record["failed"] else "done",
            "validation_hard_pct": statistics.mean(accuracy[k] for k in range(2, config.digits)),
            "validation_common_pct": statistics.mean(accuracy[k] for k in design["common_cascades"]),
            "train_seconds": record.get("train_seconds")}


def preview(root: Path, design: dict, source: dict) -> list[dict]:
    rows = []
    for name, config in screen_configs(design).items():
        run = run_directory(root, design, config, selection=True)
        if (run / "metrics.json").exists() or (run / "failed.json").exists():
            rows.append(validation_row(name, config, run, source, design))
    return rows


def train_screen(root: Path, design: dict) -> list[dict]:
    configs = screen_configs(design)
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    name = "exp12-smoke" if design["smoke"] else "exp12"
    output = runs / f"{name}-screen"
    # Share only the exclusion lock: never compete with the registered GPU worker.
    with study_lock(runs / f"{name}.lock"):
        device = resolve_device("cpu" if design["smoke"] else "cuda")
        source = environment(device)
        if not design["smoke"] and (source["git_dirty"] is not False or not source["git_commit"]):
            raise ValueError("Run the standalone screen from a clean Git worktree")
        output.mkdir(exist_ok=True)
        freeze(output / "plan.json", {"source": source, "common_cascades": design["common_cascades"],
                                      "configs": {k: asdict(v) for k, v in configs.items()}})
        log = timestamped_log(runs / f"{name}-screen-pipeline.log")
        log(f"Stage 1: validation screen only, {len(configs)} cells")
        rows = []
        for cell, config in configs.items():
            verify_source(source, device)
            [run] = sweep(config, output, [config.blocks], [config.loops], [config.budget],
                          [config.lr], [config.init_seed], device, log)
            verify_source(source, device)
            rows.append(validation_row(cell, config, run, source, design))
        write_rows(output / "validation.csv", rows)
        log(f"Done: {output.name}/validation.csv (screen only, no test scores)")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    parser.add_argument("--train", action="store_true", help="run the separate one-seed screen")
    args = parser.parse_args()
    root = args.root.resolve()
    frozen = json.loads((root / "results" / "experiment-12" / "plan.json").read_text(encoding="utf-8"))
    design = frozen["design"]
    torch.set_num_threads(1)
    rows = (train_screen(root, design) if args.train
            else preview(root, design, frozen["source"]))
    print(f"Validation only: {len(rows)}/{len(design['cells'])} cells available, "
          f"seed {design['selection_seeds'][0]}, rate {RATE:g}. Not a tuned comparison.")
    print("Cell                  Status      Hard %   Common %")
    for row in rows:
        print(f"{row['cell']:<21} {row['status']:<10} {row['validation_hard_pct']:7.2f} "
              f"{row['validation_common_pct']:10.2f}")


if __name__ == "__main__":
    main()
