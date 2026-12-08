"""Benchmark complete eager and CUDA-graph training runs without retaining checkpoints.

Run from the repository root. Both modes use the same seeds, batches, model sizes and
validation schedule. AdamW's capturable arithmetic differs, so this is a timing comparison,
not an experiment testing an accuracy hypothesis.
"""

import argparse
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from loopbudget.train import TrainConfig, environment, resolve_device, train, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--loops", type=int, nargs="+", default=[3])
    parser.add_argument("--output", type=Path, help="save timings and environment as JSON")
    args = parser.parse_args()
    if args.steps < 10 or args.rounds < 1 or min(args.loops) < 1:
        parser.error("Use steps >= 10, rounds >= 1, and positive loop counts")
    device = resolve_device("cuda")
    records = []
    with tempfile.TemporaryDirectory(prefix="loopbudget-graph-benchmark-") as directory:
        for loops in args.loops:
            for repetition in range(args.rounds):
                for graph in ((False, True) if repetition % 2 == 0 else (True, False)):
                    mode = "graph" if graph else "eager"
                    config = TrainConfig(loops=loops, budget=args.steps * 2 * loops,
                                         init_seed=repetition, data_seed=repetition,
                                         cuda_graph=graph)
                    output = Path(directory) / f"loops{loops}-round{repetition}-{mode}"
                    started = time.perf_counter()
                    result = train(config, output, device, log=lambda _: None)
                    wall = time.perf_counter() - started
                    record = {
                        "loops": loops, "round": repetition + 1, "mode": mode,
                        "steps": config.steps, "train_seconds": result["train_seconds"],
                        "setup_seconds": result.get("cuda_graph_setup_seconds", 0.0),
                        "wall_seconds": wall,
                        "steps_per_second": config.steps / result["train_seconds"],
                        "peak_allocated_mib": result["peak_allocated_mib"],
                        "config": result["config"],
                    }
                    records.append(record)
                    print(f"loops={loops} round={repetition + 1} mode={mode} "
                          f"train_s={record['train_seconds']:.3f} "
                          f"setup_s={record['setup_seconds']:.3f} wall_s={wall:.3f} "
                          f"steps_per_s={record['steps_per_second']:.1f}", flush=True)
    summaries = []
    for loops in args.loops:
        modes = {}
        for mode in ("eager", "graph"):
            runs = [r for r in records if r["loops"] == loops and r["mode"] == mode]
            modes[mode] = {key: statistics.median(r[key] for r in runs)
                           for key in ("train_seconds", "wall_seconds", "setup_seconds",
                                       "steps_per_second")}
        train_speedup = modes["eager"]["train_seconds"] / modes["graph"]["train_seconds"]
        wall_speedup = modes["eager"]["wall_seconds"] / modes["graph"]["wall_seconds"]
        summaries.append({"loops": loops, "medians": modes, "train_speedup": train_speedup,
                          "wall_speedup": wall_speedup})
        print(f"loops={loops} median_train_speedup={train_speedup:.2f}x "
              f"median_wall_speedup={wall_speedup:.2f}x "
              f"graph_setup_s={modes['graph']['setup_seconds']:.3f}", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, {"environment": environment(device),
                                 "records": records, "summaries": summaries})
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
