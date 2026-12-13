"""Experiment 11: compute-optimal loop counts on eight-digit addition (an IsoFLOP study).

See docs/protocol-11.md. Run from a clean, pinned worktree; --root selects where outputs go.
--plan prints the design without training; --smoke uses tiny disposable CPU settings and
separate output names; --write only rebuilds the report from finished budgets.
"""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import numpy as np
import torch

CODE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from loopbudget import isoflop  # noqa: E402
from loopbudget.data import EVAL_SEED, VOCAB  # noqa: E402
from loopbudget.train import (TrainConfig, environment, evaluate_losses, evaluate_run,  # noqa: E402
                              resolve_device, run_name, sweep, training_flops)
from run_experiment_1 import keep_awake  # noqa: E402
from run_experiment_6 import plt  # noqa: E402
from run_experiment_10 import (checked_buckets, freeze, read_record, study_lock,  # noqa: E402
                               test_score, verify_source, write_rows)

LOOPS = (1, 2, 4, 8)
BUDGETS = (24_000, 48_000, 96_000, 192_000, 384_000)
GRID = (1e-3, 3e-3, 6e-3)
EDGE = {1e-3: 3e-4, 6e-3: 1.2e-2}
SEEDS = (501, 502)
TEST_SEED = 20261213
CHANCE_LOSS = math.log(len(VOCAB))


def study_plan(smoke: bool = False) -> dict:
    if smoke:
        base = TrainConfig(digits=3, width=16, heads=2, batch_size=4, budget=24, evaluations=2,
                           eval_per_bucket=3)
        loops, budgets, grid = (1, 2), (24, 48), (1e-3, 3e-3)
        edge, seeds, test_per_bucket = {1e-3: 3e-4, 3e-3: 6e-3}, (1,), 4
    else:
        base = TrainConfig(digits=8, width=128, heads=4, blocks=2, budget=BUDGETS[0],
                           cuda_graph=True)
        loops, budgets, grid, edge, seeds, test_per_bucket = (LOOPS, BUDGETS, GRID, EDGE, SEEDS,
                                                              400)
    cells = []
    for budget in budgets:
        for count in loops:
            config = replace(base, loops=count, budget=budget)
            cells.append({"id": cell_id(count, budget), "loops": count, "budget": budget,
                          "updates": config.steps,
                          "example_draws": config.steps * config.batch_size,
                          "estimated_training_flops": training_flops(config)})
    return {"version": 1, "smoke": smoke, "base": asdict(base), "loops": list(loops),
            "budgets": list(budgets), "grid": list(grid),
            "edge": {str(k): v for k, v in edge.items()}, "seeds": list(seeds),
            "validation_seed": EVAL_SEED, "test_seed": TEST_SEED,
            "test_per_bucket": test_per_bucket,
            "selection_cascades": list(range(base.digits)),
            "primary_cascades": list(range(2, base.digits)),
            "learning_c0_pct": 90, "chance_loss": CHANCE_LOSS, "cells": cells}


def cell_id(loops: int, budget: int) -> str:
    return f"l{loops}-B{budget}"


def run_config(plan: dict, loops: int, budget: int, lr: float, seed: int) -> TrainConfig:
    return replace(TrainConfig(**plan["base"]), loops=loops, budget=budget, lr=lr,
                   init_seed=seed, data_seed=seed)


def output_dir(root: Path, plan: dict) -> Path:
    return root / "runs" / ("exp11-smoke" if plan["smoke"] else "exp11")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loss_score(run: Path, config: TrainConfig, split: str, per_bucket: int,
               eval_seed: int) -> dict[int, float]:
    report = json.loads((run / f"eval-{split}-loss.json").read_text(encoding="utf-8"))
    if (report["split"] != split or report["per_bucket"] != per_bucket
            or report["eval_seed"] != eval_seed or report["trained_loops"] != config.loops
            or report["checkpoint_sha256"] != sha256(run / "checkpoint.pt")
            or set(report["losses"]) != {str(k) for k in range(config.digits + 1)}
            or not all(math.isfinite(v) for v in report["losses"].values())):
        raise ValueError(f"Loss evaluation does not match the frozen study: {run}")
    return {int(key): value for key, value in report["losses"].items()}


def selection_loss(run: Path, config: TrainConfig, record: dict, plan: dict) -> float:
    """Mean validation output-token loss over cascades 0..digits-1; divergence scores chance."""
    if record["failed"]:
        return plan["chance_loss"]
    losses = loss_score(run, config, "validation", config.eval_per_bucket, plan["validation_seed"])
    return statistics.mean(losses[k] for k in plan["selection_cascades"])


def pick_rate(scores: dict[float, list[float]]) -> float:
    """Lowest mean validation loss; ties go to the lower rate."""
    return min(sorted(scores), key=lambda rate: statistics.mean(scores[rate]))


def run_budget(root: Path, results: Path, plan: dict, budget: int, source: dict,
               device: torch.device, log: Callable[[str], None], workers: int) -> dict:
    out = output_dir(root, plan)
    base = TrainConfig(**plan["base"])
    edge = {float(key): value for key, value in plan["edge"].items()}

    def train(loops: list[int], rates: list[float]) -> None:
        sweep(replace(base, budget=budget), out, [base.blocks], loops, [budget], rates,
              plan["seeds"], device, log, workers=workers)
        verify_source(source, device)

    def saved(loops: int, rate: float, seed: int) -> tuple[Path, TrainConfig, dict]:
        config = run_config(plan, loops, budget, rate, seed)
        run = out / run_name(config)
        return run, config, read_record(run, config, source)

    def validate(loops: int, rate: float) -> tuple[list[float], dict]:
        values, evidence = [], {}
        for seed in plan["seeds"]:
            run, config, record = saved(loops, rate, seed)
            if not record["failed"] and not (run / "eval-validation-loss.json").exists():
                evaluate_losses(run, "validation", device, config.eval_per_bucket,
                                plan["validation_seed"])
            values.append(selection_loss(run, config, record, plan))
            path = run / ("failed.json" if record["failed"] else "eval-validation-loss.json")
            evidence[path.relative_to(root).as_posix()] = sha256(path)
        return values, evidence

    runs = len(plan["loops"]) * len(plan["grid"]) * len(plan["seeds"])
    log(f"Budget {budget:,} block-steps: {runs} grid runs, {workers} worker(s)")
    train(plan["loops"], plan["grid"])
    choices = {}
    for loops in plan["loops"]:
        name = cell_id(loops, budget)
        tried = {rate: validate(loops, rate) for rate in plan["grid"]}
        selected = pick_rate({rate: value[0] for rate, value in tried.items()})
        extension = None
        if selected in (min(tried), max(tried)) and selected in edge:
            extension = edge[selected]
            log(f"Grid edge: {name} picked {selected:g}; adding {extension:g} once")
            train([loops], [extension])
            tried[extension] = validate(loops, extension)
            selected = pick_rate({rate: value[0] for rate, value in tried.items()})
        choices[name] = {
            "lr": selected, "tried": sorted(tried), "extension": extension,
            "boundary": selected in (min(tried), max(tried)),
            "validation_loss": {f"{rate:g}": statistics.mean(tried[rate][0])
                                for rate in sorted(tried)},
            "selection_sha256": {path: digest for rate in sorted(tried)
                                 for path, digest in tried[rate][1].items()}}
        log(f"Selected {name}: lr={selected:g}, validation loss="
            f"{statistics.mean(tried[selected][0]):.4f}")
    freeze(results / f"rates-B{budget}.json", choices)
    log(f"Test split for budget {budget:,}, scored after its rates were frozen")
    for loops in plan["loops"]:
        for rate in choices[cell_id(loops, budget)]["tried"]:
            for seed in plan["seeds"]:
                verify_source(source, device)
                run, config, record = saved(loops, rate, seed)
                if record["failed"]:
                    continue
                if not (run / "eval-test.json").exists():
                    evaluate_run(run, "test", device, plan["test_per_bucket"],
                                 eval_seed=plan["test_seed"])
                if not (run / "eval-test-loss.json").exists():
                    evaluate_losses(run, "test", device, plan["test_per_bucket"],
                                    plan["test_seed"])
                test_score(run, config, plan)
                loss_score(run, config, "test", plan["test_per_bucket"], plan["test_seed"])
    return choices


def collect(root: Path, results: Path, plan: dict,
            source: dict) -> tuple[list[dict], dict[str, list[tuple]], list[int]]:
    """Every finished run of every fully scored budget, in budget order."""
    out = output_dir(root, plan)
    primary = plan["primary_cascades"]
    rows, histories, done = [], {}, []
    for budget in plan["budgets"]:
        path = results / f"rates-B{budget}.json"
        if not path.exists():
            break
        choices = json.loads(path.read_text(encoding="utf-8"))
        batch, curves = [], {}
        try:
            for loops in plan["loops"]:
                choice = choices[cell_id(loops, budget)]
                for rate in choice["tried"]:
                    for seed in plan["seeds"]:
                        config = run_config(plan, loops, budget, rate, seed)
                        run = out / run_name(config)
                        record = read_record(run, config, source)
                        digits = range(config.digits + 1)
                        if record["failed"]:
                            validation = {k: 0.0 for k in digits}
                            accuracy = {k: 0.0 for k in digits}
                            losses = {k: plan["chance_loss"] for k in digits}
                            history = []
                        else:
                            validation = checked_buckets(record["validation"]["buckets"], config,
                                                         config.eval_per_bucket)
                            accuracy = test_score(run, config, plan)
                            losses = loss_score(run, config, "test", plan["test_per_bucket"],
                                                plan["test_seed"])
                            history = record["history"]
                        onset = next((h["step"] for h in history
                                      if 100 * h["validation"]["0"] >= plan["learning_c0_pct"]),
                                     None)
                        curves[run.name] = [(h["step"], h["block_steps"], 100 * h["validation"]["0"],
                                             loops, rate) for h in history]
                        batch.append({
                            "cell": cell_id(loops, budget), "loops": loops, "budget": budget,
                            "block_steps": budget, "updates": config.steps,
                            "estimated_training_flops": training_flops(config), "lr": rate,
                            "seed": seed, "grid_rate": rate in plan["grid"],
                            "selected": rate == choice["lr"], "boundary": choice["boundary"],
                            "status": "diverged" if record["failed"] else "done",
                            "learned": validation[0] >= plan["learning_c0_pct"],
                            "onset_updates": onset, "validation_c0": validation[0],
                            "validation_selection_loss": selection_loss(run, config, record, plan),
                            "test_hard_loss": statistics.mean(losses[k] for k in primary),
                            "test_hard_accuracy": statistics.mean(accuracy[k] for k in primary),
                            "train_seconds": record.get("train_seconds"),
                            **{f"test_c{k}": accuracy[k] for k in digits},
                            **{f"loss_c{k}": losses[k] for k in digits}})
        except FileNotFoundError:
            break
        rows += batch
        histories.update(curves)
        done.append(budget)
    return rows, histories, done


def summarize(rows: list[dict], plan: dict, done: list[int]) -> list[dict]:
    cells = []
    for budget in done:
        for loops in plan["loops"]:
            chosen = sorted((r for r in rows if r["budget"] == budget and r["loops"] == loops
                             and r["selected"]), key=lambda r: r["seed"])
            logs = [math.log(r["test_hard_loss"]) for r in chosen]
            first = chosen[0]
            cells.append({
                "cell": first["cell"], "loops": loops, "budget": budget,
                "updates": first["updates"],
                "estimated_training_flops": first["estimated_training_flops"],
                "lr": first["lr"], "boundary": first["boundary"], "seeds": len(chosen),
                "learned_seeds": sum(r["learned"] for r in chosen),
                "log_hard_loss": statistics.mean(logs),
                "hard_loss_geomean": math.exp(statistics.mean(logs)),
                "hard_accuracy": statistics.mean(r["test_hard_accuracy"] for r in chosen),
                **{f"log_loss_s{r['seed']}": math.log(r["test_hard_loss"]) for r in chosen},
                **{f"accuracy_s{r['seed']}": r["test_hard_accuracy"] for r in chosen}})
    return cells


def analyze(cells: list[dict], rows: list[dict], plan: dict, done: list[int]) -> dict:
    def optima(key: str, minimize: bool) -> dict[int, tuple[float, bool]]:
        return isoflop.optimal_loops({(c["loops"], c["budget"]): c[key] for c in cells}, minimize)

    result: dict = {"loss": optima("log_hard_loss", True),
                    "accuracy": optima("hard_accuracy", False),
                    "seed_loss": {s: optima(f"log_loss_s{s}", True) for s in plan["seeds"]},
                    "seed_accuracy": {s: optima(f"accuracy_s{s}", False) for s in plan["seeds"]}}
    if len(done) >= 2:
        for metric in ("loss", "accuracy"):
            result[f"h16_{metric}"] = isoflop.decide_h16(
                {b: v[0] for b, v in result[metric].items()},
                [{b: v[0] for b, v in result[f"seed_{metric}"][s].items()} for s in plan["seeds"]])
    result["h17"] = isoflop.decide_h17([r for r in rows if r["grid_rate"]])
    result["fit"] = isoflop.fit_separable([c["updates"] for c in cells],
                                          [c["loops"] for c in cells],
                                          [c["hard_loss_geomean"] for c in cells])
    if len(done) >= 3:
        held = [c for c in cells if c["budget"] != done[-1]]
        fit = isoflop.fit_separable([c["updates"] for c in held], [c["loops"] for c in held],
                                    [c["hard_loss_geomean"] for c in held])
        target = [c for c in cells if c["budget"] == done[-1]]
        predicted = isoflop.predict_separable(fit, [c["updates"] for c in target],
                                              [c["loops"] for c in target])
        result["holdout"] = {"fit": fit, "budget": done[-1], "cells": [
            {"loops": c["loops"], "observed": c["hard_loss_geomean"], "predicted": float(p)}
            for c, p in zip(target, predicted)],
            "predicted_optimum": isoflop.separable_optimal_loops(fit, done[-1]),
            "observed_optimum": result["loss"][done[-1]][0]}
    return result


def fmt_loops(value: tuple[float, bool]) -> str:
    return f"{value[0]:.2f}" + ("" if value[1] else " (edge)")


def short(budget: int) -> str:
    return f"{budget / 1000:g}k" if budget >= 1000 else str(budget)


def write_report(results: Path, plan: dict, source: dict, rows: list[dict], cells: list[dict],
                 done: list[int], result: dict) -> None:
    complete = len(done) == len(plan["budgets"])
    status = "" if complete else f"INTERIM ({len(done)}/{len(plan['budgets'])} budgets) - "
    lines = [f"# {'SMOKE TEST ONLY - ' if plan['smoke'] else ''}{status}Experiment 11: "
             "compute-optimal loop counts", "",
             f"Source commit: `{source['git_commit']}`. Test seed {plan['test_seed']}, "
             f"{plan['test_per_bucket']} problems per cascade. Seeds {plan['seeds']}. "
             f"Finished budgets: {', '.join(f'{b:,}' for b in done)} block-steps.", "",
             "Each cell is one loop count at one compute budget, trained at every grid rate; the "
             "rate with the lowest mean validation loss is selected per cell and only its test "
             "results enter the IsoFLOP analysis. Hard loss is the mean teacher-forced "
             f"output-token cross-entropy on test cascades {plan['primary_cascades']}; hard "
             "accuracy is exact match on the same cascades.", ""]
    if not complete:
        lines += ["**Interim:** decisions below are not final until every budget has "
                  "finished; nothing in the design changes in response to them.", ""]
    lines += ["## H16: does the compute-optimal loop count grow with compute?", "",
              "| Block-steps | Est. FLOPs | L* (loss) | " +
              " | ".join(f"L* seed {s}" for s in plan["seeds"]) + " | L* (accuracy) |",
              "| ---: | ---: | ---: | " + " | ".join("---:" for _ in plan["seeds"]) + " | ---: |"]
    flops = {c["budget"]: c["estimated_training_flops"] for c in cells if c["loops"] == 1}
    for budget in done:
        seeds = " | ".join(fmt_loops(result["seed_loss"][s][budget]) for s in plan["seeds"])
        lines.append(f"| {budget:,} | {flops.get(budget, float('nan')):.2e} | "
                     f"{fmt_loops(result['loss'][budget])} | {seeds} | "
                     f"{fmt_loops(result['accuracy'][budget])} |")
    lines.append("")
    for metric in ("loss", "accuracy"):
        decision = result.get(f"h16_{metric}")
        if decision:
            label = "primary, hard loss" if metric == "loss" else "secondary, hard accuracy"
            lines.append(f"- {label}: exponent {decision['slope']:+.3f} (L* ~ compute^exponent); "
                         f"single-seed exponents {', '.join(f'{s:+.3f}' for s in decision['seed_slopes'])}; "
                         f"L* ratio largest/smallest budget {decision['ratio']:.2f}. "
                         f"Verdict: **{decision['verdict']}**.")
    h17 = result["h17"]
    lines += ["", "## H17: are learning failures gated by updates rather than compute?", "",
              f"Across {h17['runs']} grid-rate runs, the best per-rate threshold on optimizer "
              f"updates misclassifies {h17['errors']['updates']} runs and the best threshold on "
              f"block-steps misclassifies {h17['errors']['block_steps']}. "
              f"Verdict: **{h17['verdict']}**.", "",
              "| Rate | Runs | Update threshold | Errors | Block-step threshold | Errors |",
              "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for rate, detail in h17["by_rate"].items():
        u, b = detail["updates"], detail["block_steps"]
        lines.append(f"| {rate:g} | {u['runs']} | {u['threshold']:,} | {u['errors']} | "
                     f"{b['threshold']:,} | {b['errors']} |")
    lines += ["", "## Cells at the selected rate", "",
              "Geometric-mean hard loss / mean hard accuracy (%) / learned seeds / selected rate.", "",
              "| Loops | " + " | ".join(f"{b:,}" for b in done) + " |",
              "| ---: | " + " | ".join("---" for _ in done) + " |"]
    for loops in plan["loops"]:
        entries = []
        for budget in done:
            c = next(c for c in cells if c["loops"] == loops and c["budget"] == budget)
            edge = "*" if c["boundary"] else ""
            entries.append(f"{c['hard_loss_geomean']:.3f} / {c['hard_accuracy']:.1f} / "
                           f"{c['learned_seeds']}/{c['seeds']} / {c['lr']:g}{edge}")
        lines.append(f"| {loops} | " + " | ".join(entries) + " |")
    lines += ["", "`*` = the selected rate is still at the edge of the rates tried.", ""]
    fit = result["fit"]
    lines += ["## Exploratory: separable fit", "",
              "Loss = E + A (U/u0)^-alpha + B L^-beta, U = updates, L = loops, fitted to the "
              "cells above. Under fixed block-steps this implies L* ~ compute^(alpha/(alpha+beta)).", "",
              f"- All finished budgets: E={fit['E']:.4f}, A={fit['A']:.4f}, B={fit['B']:.4f}, "
              f"alpha={fit['alpha']:.2f}, beta={fit['beta']:.2f}, u0={fit['u0']:,.0f}; "
              f"RMS log error {fit['rms_log_error']:.3f}; implied exponent "
              + (f"{fit['exponent']:.3f}." if fit["exponent"] is not None else "undefined.")]
    if "holdout" in result:
        hold = result["holdout"]
        lines.append(f"- Fitted without the {hold['budget']:,} budget, the model predicts its "
                     f"optimal loop count {hold['predicted_optimum']:.2f} (observed "
                     f"{hold['observed_optimum']:.2f}) and these losses:")
        lines += ["", "| Loops | Observed | Predicted | Ratio |", "| ---: | ---: | ---: | ---: |"]
        for c in hold["cells"]:
            lines.append(f"| {c['loops']} | {c['observed']:.4f} | {c['predicted']:.4f} | "
                         f"{c['predicted'] / c['observed']:.2f} |")
    lines += ["", "## Interpretation limits", "",
              "- One task (eight-digit addition), one width and two stored blocks; loop counts "
              "and budgets are powers of two, so optima between grid points come from a "
              "quadratic fit in log2(loops).",
              "- Two seeds per rate; the selected rate and its test result come from the same "
              "seeds (different splits), which can slightly favour every cell equally.",
              "- An exponent from five budgets is a description of this range, not an "
              "extrapolation guarantee.", "",
              "![IsoFLOP curves](isoflop.png)", "", "![Loss and learning on the loop-update "
              "lattice](lattice.png)", "", "![Learning curves against updates and "
              "block-steps](onset.png)", "", "![IsoFLOP curves at each fixed rate](rates.png)", ""]
    (results / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def plot(results: Path, plan: dict, rows: list[dict], cells: list[dict],
         histories: dict[str, list[tuple]], done: list[int], result: dict) -> None:
    colors = plt.cm.viridis([i / max(1, len(plan["budgets"]) - 1)
                             for i in range(len(plan["budgets"]))])
    color = {budget: colors[i] for i, budget in enumerate(plan["budgets"])}
    loops = plan["loops"]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for budget in done:
        group = sorted((c for c in cells if c["budget"] == budget), key=lambda c: c["loops"])
        xs = [c["loops"] for c in group]
        axes[0].plot(xs, [c["hard_loss_geomean"] for c in group], "o-", color=color[budget],
                     label=f"{short(budget)} block-steps")
        axes[1].plot(xs, [c["hard_accuracy"] for c in group], "o-", color=color[budget])
        for axis, key in ((axes[0], "loss"), (axes[1], "accuracy")):
            best, interior = result[key][budget]
            values = ([c["log_hard_loss"] for c in group] if key == "loss"
                      else [c["hard_accuracy"] for c in group])
            if interior:
                y = np.polyval(np.polyfit([math.log2(x) for x in xs], values, 2), math.log2(best))
            else:
                y = values[xs.index(round(best))]
            axis.plot([best], [math.exp(y) if key == "loss" else y], "*", markersize=15,
                      color=color[budget], markeredgecolor="black")
    axes[0].set_yscale("log")
    for axis, label in ((axes[0], "test hard loss (nats/token, log scale)"),
                        (axes[1], "test hard accuracy, %")):
        axis.set_xscale("log", base=2)
        axis.set_xticks(loops, [str(x) for x in loops])
        axis.set_xlabel("loops (2 stored blocks)")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[0].set_title("IsoFLOP curves: loss (star = fitted optimum)")
    axes[1].set_title("IsoFLOP curves: accuracy")
    axes[0].legend(fontsize=8)
    axis = axes[2]
    budgets = list(done)
    for metric, marker, label in (("loss", "o", "L* from loss"), ("accuracy", "s", "L* from accuracy")):
        axis.plot(budgets, [result[metric][b][0] for b in budgets], marker, markersize=8,
                  label=label, alpha=0.9 if metric == "loss" else 0.6)
    for seed in plan["seeds"]:
        axis.plot(budgets, [result["seed_loss"][seed][b][0] for b in budgets], "x", color="gray",
                  alpha=0.7)
    decision = result.get("h16_loss")
    if decision:
        intercept = (np.mean(np.log2([result["loss"][b][0] for b in budgets]))
                     - decision["slope"] * np.mean(np.log2(budgets)))
        line = [2 ** (intercept + decision["slope"] * math.log2(b)) for b in budgets]
        axis.plot(budgets, line, "-", color="black",
                  label=f"fit: L* ~ C^{decision['slope']:.2f}")
    fit = result["fit"]
    if fit["exponent"] is not None:
        axis.plot(budgets, [isoflop.separable_optimal_loops(fit, b) for b in budgets], "--",
                  color="tab:red", label=f"separable model: C^{fit['exponent']:.2f}")
    axis.set_xscale("log", base=2)
    axis.set_yscale("log", base=2)
    axis.set_xticks(budgets, [short(b) for b in budgets])
    axis.set_xlabel("training compute (block-steps)")
    axis.set_ylabel("compute-optimal loops L*")
    axis.set_title("Optimal loop count against compute (x = single seeds)")
    axis.grid(alpha=0.3, which="both")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(results / "isoflop.png", dpi=150)
    plt.close(figure)

    updates = sorted({c["updates"] for c in cells})
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.2))
    grid_runs = [r for r in rows if r["grid_rate"]]
    for axis, title, value in (
            (axes[0], "Geometric-mean test hard loss at the selected rate",
             lambda l, u: next((c["hard_loss_geomean"] for c in cells
                                if c["loops"] == l and c["updates"] == u), None)),
            (axes[1], "Fraction of grid-rate runs that learned (validation c0 >= 90%)",
             lambda l, u: (statistics.mean(r["learned"] for r in grid_runs
                                           if r["loops"] == l and r["updates"] == u)
                           if any(r["loops"] == l and r["updates"] == u for r in grid_runs)
                           else None))):
        matrix = [[value(l, u) for u in updates] for l in loops]
        data = [[float("nan") if v is None else (math.log10(v) if axis is axes[0] else v)
                 for v in row] for row in matrix]
        image = axis.imshow(data, cmap="viridis_r" if axis is axes[0] else "viridis",
                            aspect="auto", origin="lower")
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                if v is not None:
                    axis.text(j, i, f"{v:.3f}" if axis is axes[0] else f"{v:.2f}",
                              ha="center", va="center", fontsize=7, color="white")
        axis.set_xticks(range(len(updates)), [f"{u / 1000:g}k" for u in updates], rotation=45)
        axis.set_yticks(range(len(loops)), [str(l) for l in loops])
        axis.set_xlabel("optimizer updates (diagonals = equal compute)")
        axis.set_ylabel("loops")
        axis.set_title(title, fontsize=10)
        figure.colorbar(image, ax=axis, label="log10 loss" if axis is axes[0] else "fraction")
    figure.tight_layout()
    figure.savefig(results / "lattice.png", dpi=150)
    plt.close(figure)

    rate = plan["grid"][len(plan["grid"]) // 2]
    loop_colors = {l: plt.cm.plasma(i / max(1, len(loops) - 1) * 0.85) for i, l in enumerate(loops)}
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for curve in histories.values():
        if not curve or curve[0][4] != rate:
            continue
        count = curve[0][3]
        for axis, index in ((axes[0], 0), (axes[1], 1)):
            axis.plot([p[index] for p in curve], [p[2] for p in curve], "-", alpha=0.35,
                      color=loop_colors[count], linewidth=1)
    for count in loops:
        axes[0].plot([], [], color=loop_colors[count], label=f"{count} loops")
    for axis, label in ((axes[0], "optimizer updates"), (axes[1], "block-steps (compute)")):
        axis.set_xscale("log")
        axis.set_xlabel(label)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("validation cascade-0 accuracy, %")
    axes[0].set_title(f"Learning curves at rate {rate:g}, every budget and seed")
    axes[1].set_title("Same runs against compute")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(results / "onset.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, len(plan["grid"]), figsize=(5 * len(plan["grid"]), 4),
                                sharey=True)
    for axis, rate in zip(axes, plan["grid"]):
        for budget in done:
            points = []
            for count in loops:
                runs = [r for r in rows if r["budget"] == budget and r["loops"] == count
                        and r["lr"] == rate]
                if runs:
                    points.append((count, math.exp(statistics.mean(
                        math.log(r["test_hard_loss"]) for r in runs))))
            axis.plot([p[0] for p in points], [p[1] for p in points], "o-", color=color[budget],
                      label=short(budget))
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.set_xticks(loops, [str(x) for x in loops])
        axis.set_title(f"fixed rate {rate:g}")
        axis.set_xlabel("loops")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("test hard loss (geometric mean of seeds)")
    axes[0].legend(fontsize=8, title="block-steps")
    figure.tight_layout()
    figure.savefig(results / "rates.png", dpi=150)
    plt.close(figure)


def write_results(root: Path, results: Path, plan: dict, source: dict) -> list[int]:
    rows, histories, done = collect(root, results, plan, source)
    if not done:
        return done
    cells = summarize(rows, plan, done)
    write_rows(results / "runs.csv", rows)
    write_rows(results / "cells.csv", cells)
    result = analyze(cells, rows, plan, done)
    write_report(results, plan, source, rows, cells, done, result)
    plot(results, plan, rows, cells, histories, done, result)
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=CODE_ROOT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--workers", type=int, default=2,
                        help="concurrent training processes; affects wall time only")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = study_plan(args.smoke)
    if args.plan:
        print(json.dumps(plan, indent=2))
        return
    device = resolve_device(args.device)
    source = environment(device)
    if not args.smoke and (device.type != "cuda" or source["git_dirty"] is not False
                           or source["git_commit"] is None):
        raise ValueError("Research runs require CUDA and a clean, pinned Git worktree")
    root = args.root.resolve()
    name = "exp11-smoke" if args.smoke else "exp11"
    results = root / "results" / ("experiment-11-smoke" if args.smoke else "experiment-11")
    log_path = root / "runs" / f"{name}-pipeline.log"
    results.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(message: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    with study_lock(root / "runs" / f"{name}.lock"):
        freeze(results / "plan.json", {"design": plan, "source": source})
        write_rows(results / "plan.csv", plan["cells"])
        if args.write:
            done = write_results(root, results, plan, source)
            log(f"Report rebuilt from budgets {done}")
            return
        keep_awake()
        log(f"Experiment 11: {len(plan['cells'])} cells over {len(plan['budgets'])} budgets")
        for budget in plan["budgets"]:
            run_budget(root, results, plan, budget, source, device, log, args.workers)
            done = write_results(root, results, plan, source)
            log(f"Budget {budget:,} complete; report covers {len(done)} budget(s)")
        log("Experiment 11 complete")


if __name__ == "__main__":
    main()
