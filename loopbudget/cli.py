"""Command line: python -m loopbudget {train,sweep,evaluate,summarize,select-lr,analyze,explore,dashboard} ..."""

import argparse
from pathlib import Path
import sys

from loopbudget import pointer
from loopbudget.analysis import evaluate_hypotheses, final_scores, report, select_learning_rates
from loopbudget.data import ANSWER_FORMATS, EVAL_SEED, EVAL_SPLITS
from loopbudget.explore import depth_table, onset_table, ripple_breakdown
from loopbudget.model import PLACEMENTS
from loopbudget.report import collect, plot, plot_curves, table, write_csv
from loopbudget.train import (TrainConfig, evaluate_run, find_runs, resolve_device, sweep,
                              timestamped_log, train, write_json)


SHARED = ("digits", "width", "heads", "batch_size", "warmup", "final_lr", "weight_decay",
          "evaluations", "eval_per_bucket", "train_max_cascade", "answer_format", "cuda_graph",
          "train_pool_size", "placement", "hard_mix", "hard_percent", "pointer_nodes", "pointer_max_hop",
          "hop_frontier")
PER_RUN = ("blocks", "loops", "budget", "lr", "init_seed", "data_seed")
HELP = {"budget": "training compute in block-steps = optimizer steps x applied depth "
                  "(at the plain answer length)",
        "placement": "repeat the entire stack or its early, middle or late half",
        "hard_mix": "replace one quarter of each online batch with cascade-balanced training pairs",
        "hard_percent": "reserve 0, 1, 5 or 25 percent of online addition draws for difficult cascades",
        "final_lr": "learning rate at the last step, as a fraction of --lr",
        "warmup": "fraction of steps spent on linear warmup",
        "evaluations": "validation checkpoints spread evenly over training",
        "eval_per_bucket": "validation problems per cascade length",
        "train_max_cascade": "drop training problems with longer cascades; >= digits keeps all",
        "answer_format": "addition: plain, reversed or carries; with --digits 0: pointer (end node) or trace (path)",
        "cuda_graph": "capture the training step on CUDA (new experiments only; "
                      "uses capturable AdamW)",
        "train_pool_size": "unique unordered training pairs sampled with replacement; "
                           "0 keeps online sampling",
        "pointer_nodes": "pointer map size (4-62); only with --pointer-max-hop",
        "pointer_max_hop": "pointer version 2: ask every hop count 1..k; 0 keeps hops 1, 2, 4, 8, 16",
        "hop_frontier": "pointer version 2 curriculum: train hops 1..f, probing hop f every this many "
                        "updates and adding f+1 once it reaches 90%%; 0 samples every hop"}
CHOICES = {"answer_format": (*ANSWER_FORMATS, *pointer.FORMATS), "placement": PLACEMENTS,
           "hard_percent": (0, 1, 5, 25)}


def _add_config_options(parser: argparse.ArgumentParser, names: tuple[str, ...]) -> None:
    defaults = TrainConfig()
    for name in names:
        default = getattr(defaults, name)
        if isinstance(default, bool):
            parser.add_argument("--" + name.replace("_", "-"), action="store_true",
                                help=HELP[name] + f" (default: {default})")
            continue
        parser.add_argument("--" + name.replace("_", "-"), type=int if name == "hard_percent" else type(default),
                            default=default,
                            choices=CHOICES.get(name),
                            help=HELP.get(name, "") + f" (default: {default})")


def _config(args: argparse.Namespace, names: tuple[str, ...]) -> dict:
    return {name: getattr(args, name) for name in names}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m loopbudget", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("train", help="train one model")
    _add_config_options(one, PER_RUN)
    many = commands.add_parser("sweep", help="train every combination; reruns skip finished runs")
    many.add_argument("--blocks", type=int, nargs="+", default=[2])
    many.add_argument("--loops", type=int, nargs="+", required=True)
    many.add_argument("--budgets", type=int, nargs="+", required=True,
                      help=HELP["budget"])
    many.add_argument("--lrs", type=float, nargs="+", default=[TrainConfig().lr])
    many.add_argument("--seeds", type=int, nargs="+", default=[0],
                      help="each seed sets both the initialization and the data order")
    many.add_argument("--workers", type=int, default=1,
                      help="runs trained at once, each in its own process (default: 1)")
    many.add_argument("--log", type=Path,
                      help="also append timestamped progress here, e.g. runs/demo-pipeline.log "
                           "(the dashboard reads runs/*.log)")
    for command in (one, many):
        _add_config_options(command, SHARED)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    evaluation = commands.add_parser("evaluate", help="score finished runs on a split")
    evaluation.add_argument("--runs", type=Path, required=True,
                            help="one run directory, or a directory of runs")
    evaluation.add_argument("--split", choices=EVAL_SPLITS, required=True)
    evaluation.add_argument("--per-bucket", type=int, default=400)
    evaluation.add_argument("--eval-seed", type=int, default=EVAL_SEED,
                            help=f"evaluation problem seed (default: {EVAL_SEED})")
    evaluation.add_argument("--loops", type=int, nargs="+",
                            help="test-time loop counts (exploratory; writes eval-<split>-depth.json)")
    evaluation.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    evaluation.add_argument("--force", action="store_true", help="replace existing results")

    summary = commands.add_parser("summarize", help="CSV, markdown table, and plot")
    summary.add_argument("--runs", type=Path, required=True)
    summary.add_argument("--split", choices=EVAL_SPLITS, default="validation")
    summary.add_argument("--csv", type=Path)
    summary.add_argument("--plot", type=Path)
    summary.add_argument("--curves", type=Path, help="also plot validation learning curves here")

    choose = commands.add_parser("select-lr", help="pick each arm's learning rate (protocol rule)")
    choose.add_argument("--runs", type=Path, required=True)
    choose.add_argument("--output", type=Path, help="write the choices as JSON")

    analysis = commands.add_parser("analyze", help="apply the protocol's H1/H2/H0 decision rules")
    analysis.add_argument("--runs", type=Path, required=True)
    analysis.add_argument("--split", choices=EVAL_SPLITS, default="test")
    analysis.add_argument("--output", type=Path, help="write the markdown report here")

    explore = commands.add_parser("explore", help="exploratory ripple, test-time-loop and "
                                                  "learning-onset tables")
    explore.add_argument("--runs", type=Path, required=True)
    explore.add_argument("--split", choices=EVAL_SPLITS, default="test")
    explore.add_argument("--output", type=Path, help="write the markdown here")

    board = commands.add_parser("dashboard", help="read-only live dashboard of pipelines, runs "
                                                  "and results in the browser")
    board.add_argument("--root", type=Path, default=Path("."),
                       help="repository root holding runs/, results/ and README.md (default: .)")
    board.add_argument("--port", type=int, default=8050)
    board.add_argument("--host", default="127.0.0.1",
                       help="interface to listen on (default: this computer only)")

    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)  # show progress even when output is piped
    if args.command == "dashboard":
        from loopbudget.dashboard import serve
        serve(args.root, args.host, args.port)
    elif args.command == "train":
        config = TrainConfig(**_config(args, SHARED + PER_RUN))
        train(config, args.output, resolve_device(args.device))
        print(f"Saved {args.output / 'metrics.json'}")
    elif args.command == "sweep":
        if args.workers < 1:
            parser.error("--workers must be at least 1")
        base = TrainConfig(**_config(args, SHARED))
        log = timestamped_log(args.log) if args.log else print
        runs = sweep(base, args.output, args.blocks, args.loops, args.budgets, args.lrs,
                     args.seeds, resolve_device(args.device), log, args.workers)
        log(f"Done: {len(runs)} runs in {args.output}")
    elif args.command == "evaluate":
        device = resolve_device(args.device)
        for run in find_runs(args.runs):
            path = evaluate_run(run, args.split, device, args.per_bucket, args.loops,
                                args.force, args.eval_seed)
            print(f"Saved {path}")
    elif args.command == "select-lr":
        scores, failed = final_scores(args.runs, "validation")
        choices = select_learning_rates(scores)
        for (blocks, loops), lr in choices.items():
            print(f"{blocks} x {loops}: lr {lr:g}")
        if failed:
            print("Diverged: " + ", ".join(failed))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, {f"{b}x{l}": lr for (b, l), lr in choices.items()})
            print(f"Saved {args.output}")
    elif args.command == "analyze":
        scores, failed = final_scores(args.runs, args.split)
        text = report(evaluate_hypotheses(scores), failed)
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"Saved {args.output}")
    elif args.command == "explore":
        text = (ripple_breakdown(args.runs, args.split) + "\n"
                + depth_table(args.runs, args.split) + "\n" + onset_table(args.runs))
        print(text)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
            print(f"Saved {args.output}")
    else:
        rows = collect(args.runs, args.split)
        print(table(rows))
        if args.csv:
            write_csv(rows, args.csv)
            print(f"Saved {args.csv}")
        if args.plot:
            plot(rows, args.plot)
            print(f"Saved {args.plot}")
        if args.curves:
            plot_curves(args.runs, args.curves)
            print(f"Saved {args.curves}")
