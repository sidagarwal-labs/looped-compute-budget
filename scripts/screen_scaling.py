"""Preview Experiment 12 cells without test scoring.

By default, read only matching selection records from the registered study. Use --train
for a standalone screen on an idle GPU; its outputs never enter the registered study.
--quick compares initial rates on two seeds at 10% or 20% of the scheduled updates.
--point prices a new combination of dimensions first. Only --train permits GPU work.
"""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import statistics
import sys
import time

import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget import factory  # noqa: E402
from loopbudget.model import LoopedTransformer  # noqa: E402
from loopbudget.scout import best_prefix, prefix_scores, scale_endpoints  # noqa: E402
from loopbudget.train import (TrainConfig, environment, resolve_device, run_name, sweep,  # noqa: E402
                              timestamped_log, training_flops, validation_prefix)
from run_experiment_10 import (freeze, read_record, study_lock, validation_score,  # noqa: E402
                               verify_source, write_rows)
from run_experiment_12 import cell_fields, run_config, run_directory, study_plan  # noqa: E402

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


def scale_point(design: dict, width: int, blocks: int, loops: int, digits: int,
                pool: int, updates: int) -> dict:
    """Combine dimensions without exceeding the design's largest individual workload proxies."""
    cells = design["cells"]
    configs = [TrainConfig(**c["config"]) for c in cells]
    template = next(c for c in cells if c["id"] == ("width-256" if width > 128 or blocks > 2 else "baseline"))
    config = replace(TrainConfig(**template["config"]), width=width, blocks=blocks, loops=loops,
                     digits=digits, train_pool_size=pool, budget=updates * blocks * loops)
    if (width < 128 or width % config.heads or digits not in (8, 12, 16)
            or any(getattr(config, field) > max(getattr(c, field) for c in configs)
                   for field in ("width", "blocks", "loops", "train_pool_size", "steps"))):
        raise ValueError("Use widths 128-512 divisible by 4, 8/12/16 digits and dimensions within Experiment 12 limits")

    def activation_units(c: TrainConfig) -> int:
        return c.batch_size * c.length * c.width * c.blocks * c.loops

    with torch.device("meta"):
        model = LoopedTransformer(width, config.heads, blocks, loops)
    parameters = sum(p.numel() for p in model.parameters())
    if (parameters > max(c["parameters"] for c in cells)
            or training_flops(config) > max(map(training_flops, configs))
            or activation_units(config) > max(map(activation_units, configs))):
        raise ValueError("Point exceeds a measured parameter, FLOP or activation envelope; reduce one dimension")
    return {"id": f"point-w{width}-b{blocks}-l{loops}-d{digits}-p{pool}-u{updates}",
            "stage": "preview", "config": asdict(config), "parameters": parameters, "grid": template["grid"]}


def quick_cell(root: Path, cell: dict, design: dict, source: dict, *, percent: int = 10,
               train: bool = False) -> dict:
    """Read a complete matched screen, or run one isolated cell with no test evaluations."""
    seeds = design["selection_seeds"][:2]
    if percent not in (10, 20) or cell["config"]["evaluations"] != 10 or len(seeds) != 2:
        raise ValueError("Use two seeds and 10% or 20% of a ten-checkpoint plan")
    checkpoint = percent // 10
    scores = {}
    points = {}
    for rate in cell["grid"]:
        for seed in seeds:
            config = run_config(cell, rate, seed)
            path = run_directory(root, design, config, selection=True)
            if (path / "failed.json").is_file():
                raise ValueError(f"Diverged trial: {path.name}; do not rank an incomplete screen")
            if (path / "metrics.json").is_file():
                record = read_record(path, config, source)
                points[rate, seed] = record["history"][checkpoint - 1]

    if len(points) < len(cell["grid"]) * len(seeds):
        if points:
            if train:
                raise ValueError("Partial archive; do not mix it with new measurements")
            return {"cell": cell["id"], "status": "pending"}
        points = standalone_prefixes(root, cell, design, seeds, checkpoint, train)
        if not points:
            return {"cell": cell["id"], "status": "pending"}

    for (rate, seed), point in points.items():
        config = run_config(cell, rate, seed)
        if point["step"] != (config.steps * checkpoint + config.evaluations - 1) // config.evaluations:
            raise ValueError("Not the planned prefix checkpoint")
        scores[rate, seed] = prefix_scores(point, config.digits)
    selected = best_prefix(scores, cell["grid"], seeds)
    return {"cell": cell["id"], "status": "validation only" if selected["learned"] == 2 else "unresolved",
            "trials": len(scores), "percent": percent, "updates_per_trial": next(iter(points.values()))["step"],
            **selected}


def standalone_prefixes(root: Path, cell: dict, design: dict, seeds: list[int],
                        checkpoint: int, train: bool) -> dict:
    name = "exp12-smoke" if design["smoke"] else "exp12"
    runs = root / "runs"
    output = runs / f"{name}-quick-{checkpoint}" / cell["id"]
    plan = {"cell": cell, "seeds": seeds, "checkpoint": checkpoint}
    configs = {(lr, s): run_config(cell, lr, s) for lr in cell["grid"] for s in seeds}
    paths = {key: output / f"{run_name(c)}.json" for key, c in configs.items()}
    if not all(p.is_file() for p in paths.values()):
        if not train:
            return {}
        if not design["smoke"] and design != study_plan():
            raise ValueError("New standalone screens require an unchanged Experiment 12 design")
        runs.mkdir(parents=True, exist_ok=True)
        with study_lock(runs / "research-factory.lock"), study_lock(runs / f"{name}.lock"):
            device = resolve_device("cpu" if design["smoke"] else "cuda")
            source = environment(device)
            if not design["smoke"] and (source["git_dirty"] is not False or not source["git_commit"]):
                raise ValueError("Use a clean Git checkout for a new screen")
            output.mkdir(parents=True, exist_ok=True)
            freeze(output / "plan.json", {**plan, "source": source})
            deadline = time.monotonic() + 4 * 3600

            def log(message: str) -> None:
                print(message)
                if not design["smoke"] and message.startswith("  step="):
                    hold = factory.local_hold(root, training=True)
                    if hold or time.monotonic() >= deadline:
                        raise RuntimeError(f"Screen stopped: {hold or 'time limit'}")

            for key, config in configs.items():
                if paths[key].is_file():
                    continue
                if not design["smoke"]:
                    factory.wait_until_ready(lambda: factory.local_hold(root) or factory.published_hold(),
                                             deadline, print, poll=30)
                verify_source(source, device)
                started = time.perf_counter()
                point = validation_prefix(config, device, checkpoint, log)
                elapsed = time.perf_counter() - started
                verify_source(source, device)
                freeze(paths[key], {"config": asdict(config), "checkpoint": point, "wall_seconds": elapsed})
    frozen = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    if frozen != {**plan, "source": frozen["source"]}:
        raise ValueError("Standalone screen does not match the requested plan")
    points = {}
    for key, path in paths.items():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["config"] != asdict(configs[key]):
            raise ValueError(f"Changed scout configuration: {path}")
        points[key] = saved["checkpoint"]
    return points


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
    parser.add_argument("--train", action="store_true", help="allow a separate screen when idle")
    parser.add_argument("--quick", nargs="?", type=int, choices=(10, 20), const=10,
                        help="percent of updates for each initial rate and two seeds (default 10)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--cell", help="one cell ID from the frozen design (requires --quick)")
    selection.add_argument("--frontier", action="store_true", help="preview the control and individual scale extremes")
    selection.add_argument("--point", type=int, nargs=6,
                           metavar=("WIDTH", "BLOCKS", "LOOPS", "DIGITS", "POOL", "UPDATES"),
                           help="price a custom preview; pool 0 = online, updates = full schedule")
    args = parser.parse_args()
    root = args.root.resolve()
    frozen = json.loads((root / "results" / "experiment-12" / "plan.json").read_text(encoding="utf-8"))
    design = frozen["design"]
    torch.set_num_threads(1)
    if (args.cell or args.frontier or args.point) and not args.quick:
        parser.error("--cell, --frontier and --point require --quick")
    if args.quick:
        if args.train and not (args.cell or args.point):
            parser.error("--quick --train requires one --cell or --point")
        cells = [c for c in design["cells"] if not args.cell or c["id"] == args.cell]
        if not cells:
            parser.error("Unknown cell in the frozen design")
        if args.point:
            try:
                candidate = scale_point(design, *args.point)
            except ValueError as error:
                parser.error(str(error))
            cells = [candidate]
            config = TrainConfig(**candidate["config"])
            steps = (config.steps * args.quick + 99) // 100
            trials = 2 * len(candidate["grid"])
            print(json.dumps({"cell": candidate["id"], "parameters": candidate["parameters"],
                              "planned_updates_per_trial": steps, "trials": trials,
                              "total_preview_draws": steps * config.batch_size * trials,
                              "total_preview_flops": training_flops(config) * steps * trials / config.steps,
                              "rates": candidate["grid"]}))
        if args.frontier:
            endpoints = scale_endpoints([cell_fields(c) for c in cells])
            cells = [c for c in cells if c["id"] in endpoints]
        print(f"{args.quick}% validation preview. No test claims. Fewer than two learned seeds = unresolved.")
        for cell in cells:
            print(json.dumps(quick_cell(root, cell, design, frozen["source"], percent=args.quick, train=args.train)))
        return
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
