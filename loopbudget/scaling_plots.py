"""Figures for the cross-experiment synthesis (docs/scaling-analysis.md).

Rules: seed values are always drawn; lines only join cells that differ in the plotted factor
alone (same rate, schedule, task, numerics); markers are hollow when not every seed learned.
No curve is fitted.
"""

from collections import defaultdict
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from loopbudget.scaling import all_learned  # noqa: E402

LOOP_COLOR = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728", 6: "#9467bd", 8: "#8c564b"}
LR_STYLE = {0.0003: ":", 0.001: "-", 0.003: "--", 0.006: "-."}
SIZE_MARKER = {"small": "o", "large": "D"}
EIGHT_DIGIT_FLOPS = (2.03397e14, 4.06795e14)  # Experiment 9's two matched-FLOP targets
BUDGETS = (12000, 24000, 48000, 96000)
# Experiment 11's 2-, 4- and 8-loop cells share Experiment 9's FLOP targets; panels laid out for
# Experiment 9's 1-versus-3-loop design leave them out (results/experiment-11 plots them all).
ISOFLOP_EXPERIMENT = 11


def _large(row: dict) -> bool:
    return row["blocks"] > 2 or row["width"] > 128


def _by(rows: list[dict], key) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def _all_learned(rows: list[dict]) -> bool:
    return all_learned(rows)


def _series(ax, points: list[tuple], color: str, marker: str, linestyle: str = "-",
            seed_dots: bool = True, size: int = 36) -> None:
    """points: (x, member rows) sorted by x; the mean joins cells, dots show each seed."""
    points = sorted(points, key=lambda p: p[0])
    means = [statistics.fmean(r["primary"] for r in members) for _, members in points]
    ax.plot([p[0] for p in points], means, linestyle=linestyle, color=color, linewidth=1.3,
            zorder=2)
    for (x, members), mean in zip(points, means):
        if seed_dots:
            ax.scatter([x] * len(members), [m["primary"] for m in members], s=8, color=color,
                       alpha=0.25, linewidths=0, zorder=1)
        ax.scatter([x], [mean], s=size, marker=marker, zorder=3, linewidths=1.5,
                   facecolors=color if _all_learned(members) else "white", edgecolors=color)


def _style_axes(ax, title: str, xlabel: str, ylabel: str = "") -> None:
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.25)
    ax.tick_params(labelsize=8)


def _legend(fig, handles: list, y: float = 0.0, columns: int = 5) -> None:
    fig.legend(handles=handles, loc="lower center", ncol=columns, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, y))


LR_HANDLES = [Line2D([], [], color="gray", linestyle=style, label=f"rate {lr:g}")
              for lr, style in LR_STYLE.items()]
HOLLOW = Line2D([], [], color="gray", marker="o", markerfacecolor="white", linestyle="",
                label="hollow: not every seed learned")


def _plain_four_digit(rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["digits"] == 4 and r["answer_format"] == "plain"
            and r["train_max_cascade"] == 20 and r["schedule"] == "cosine"]


def _eight_digit(rows: list[dict], include_isoflop: bool = True) -> list[dict]:
    return [r for r in rows if r["digits"] == 8 and r["pool"] == 0
            and (include_isoflop or r["experiment"] != ISOFLOP_EXPERIMENT)]


def _near(value: float, target: float) -> bool:
    return abs(value - target) / target < 0.01


def plot_loops(rows: list[dict], path: Path) -> None:
    """Accuracy against loop count at matched compute, one panel per budget."""
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.4), sharey=True)
    four = _plain_four_digit(rows)
    loops = (1, 2, 3, 4, 6)
    for ax, budget in zip(axes.flat[:4], BUDGETS):
        members = [r for r in four if r["block_steps"] == budget]
        for (blocks, lr), cell in sorted(_by(members, lambda r: (r["blocks"], r["lr"])).items()):
            points = [(loops.index(k), v) for k, v in
                      _by(cell, lambda r: r["loops"]).items()]
            _series(ax, points, "#d95f02" if blocks > 2 else "#1f77b4",
                    "D" if blocks > 2 else "o", LR_STYLE[lr])
        _style_axes(ax, f"4-digit, {budget:,} block-steps (cosine)", "loops", "primary accuracy, %")
        ax.set_xticks(range(len(loops)), [str(k) for k in loops])
    eight = _eight_digit(rows, include_isoflop=False)
    for ax, target in zip(axes.flat[4:], EIGHT_DIGIT_FLOPS):
        members = [r for r in eight if _near(r["flops"], target)]
        for (width, loops_, lr), cell in sorted(
                _by(members, lambda r: (r["width"], r["loops"], r["lr"])).items()):
            color = "#d95f02" if width > 128 else "#1f77b4"
            x = 0 if loops_ == 1 else 1
            mean = statistics.fmean(r["primary"] for r in cell)
            _series(ax, [(x, cell)], color, "D" if width > 128 else "o", seed_dots=True)
            below = (width, loops_, lr) == (128, 1, 0.003)  # sits just under the 0.006 cell
            ax.annotate(f"rate {lr:g}", (x, mean), textcoords="offset points",
                        xytext=(8, -9 if below else 3), fontsize=7)
        _style_axes(ax, f"8-digit, ≈{target:.1e} FLOPs (matched, cosine)".replace("e+", "e"),
                    "loops", "primary accuracy, %")
        ax.set_xticks([0, 1], ["1", "3"])
        ax.set_xlim(-0.4, 1.5)
    axes[0, 0].set_ylabel("primary accuracy, %", fontsize=8)
    handles = [Line2D([], [], color="#1f77b4", marker="o", linestyle="",
                      label="2 stored blocks / width 128"),
               Line2D([], [], color="#d95f02", marker="D", linestyle="",
                      label="6 stored blocks / width 256")] + LR_HANDLES + [HOLLOW]
    _legend(fig, handles, columns=4)
    fig.suptitle("Loops at matched compute: the effect depends on budget and rate "
                 "(dots = seeds, marker = seed mean)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_compute(rows: list[dict], path: Path) -> None:
    """Accuracy against estimated training FLOPs and against optimizer updates."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), sharey=True)
    four = _plain_four_digit(rows)
    eight = _eight_digit(rows)
    for column, (axis_name, key) in enumerate((("estimated training FLOPs", "flops"),
                                               ("optimizer updates", "steps"))):
        top, bottom = axes[0, column], axes[1, column]
        cells = _by(four, lambda r: (r["blocks"], r["loops"], r["lr"]))
        for (blocks, loops, lr), cell in sorted(cells.items()):
            points = [(v[0][key], v) for v in _by(cell, lambda r: r["steps"]).values()]
            _series(top, points, LOOP_COLOR[loops], "D" if blocks > 2 else "o", LR_STYLE[lr],
                    size=28)
        _style_axes(top, f"4-digit addition vs {axis_name}", axis_name, "primary accuracy, %")
        top.set_xscale("log")
        cells = _by(eight, lambda r: (r["width"], r["loops"], r["lr"]))
        for (width, loops, lr), cell in sorted(cells.items()):
            points = [(v[0][key], v) for v in _by(cell, lambda r: r["steps"]).values()]
            _series(bottom, points, LOOP_COLOR[loops], "D" if width > 128 else "o", LR_STYLE[lr],
                    size=28)
        _style_axes(bottom, f"8-digit addition vs {axis_name}", axis_name, "primary accuracy, %")
        bottom.set_xscale("log")
    handles = [Line2D([], [], color=c, marker="o", linestyle="", label=f"{k} loop{'s' * (k > 1)}")
               for k, c in LOOP_COLOR.items()]
    handles += [Line2D([], [], color="gray", marker="o", linestyle="", label="2 blocks / width 128"),
                Line2D([], [], color="gray", marker="D", linestyle="",
                       label="6 blocks / width 256")] + LR_HANDLES + [HOLLOW]
    _legend(fig, handles, columns=6)
    fig.suptitle("Compute and optimizer updates (every line keeps one rate; "
                 "tasks and schedules are never mixed)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _eight_designs() -> list[tuple[str, int, object]]:
    """(label, loops, membership test) for the 8-digit width comparisons."""
    def flops(target):
        return lambda r: _near(r["flops"], target)

    return [("equal FLOPs 2.0e14", 1, flops(EIGHT_DIGIT_FLOPS[0])),
            ("equal FLOPs 4.1e14", 1, flops(EIGHT_DIGIT_FLOPS[1])),
            ("equal FLOPs 2.0e14", 3, flops(EIGHT_DIGIT_FLOPS[0])),
            ("equal FLOPs 4.1e14", 3, flops(EIGHT_DIGIT_FLOPS[1])),
            ("equal updates 48,000", 1, lambda r: r["steps"] == 48000)]


def plot_parameters(rows: list[dict], path: Path) -> None:
    """Stored parameters and weight sharing at matched compute or matched updates."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9), sharey=True)
    four = _plain_four_digit(rows)
    ax = axes[0]
    colors = dict(zip(BUDGETS, ("#9ecae1", "#4292c6", "#2171b5", "#08306b")))
    for budget in BUDGETS:
        members = [r for r in four if r["block_steps"] == budget and r["loops"] == 1]
        large = [c for c in _by([r for r in members if r["blocks"] == 6],
                                lambda r: r["lr"]).values()]
        for lr, small in sorted(_by([r for r in members if r["blocks"] == 2],
                                    lambda r: r["lr"]).items()):
            for big in large:
                ax.plot([small[0]["parameters"], big[0]["parameters"]],
                        [statistics.fmean(r["primary"] for r in small),
                         statistics.fmean(r["primary"] for r in big)], LR_STYLE[lr],
                        color=colors[budget], linewidth=1.3, zorder=2)
                _series(ax, [(small[0]["parameters"], small)], colors[budget], "o", size=30)
                _series(ax, [(big[0]["parameters"], big)], colors[budget], "D", size=30)
    _style_axes(ax, "4-digit, 1 loop: 2 vs 6 stored blocks\n(matched block-steps; 6 blocks get 3x fewer updates)",
                "stored parameters", "primary accuracy, %")
    ax.set_xscale("log")
    ax.legend(handles=[Line2D([], [], color=color, label=f"{budget:,} block-steps")
                       for budget, color in colors.items()], fontsize=7, loc="lower left")
    ax = axes[1]
    for blocks, loops, label, color, marker in ((2, 3, "2 blocks x 3 loops (shared)", "#2ca02c", "o"),
                                                (6, 1, "6 blocks x 1 loop (untied)", "#d95f02", "D")):
        members = [r for r in four if r["blocks"] == blocks and r["loops"] == loops
                   and r["lr"] == 0.001 and r["block_steps"] in BUDGETS]
        _series(ax, [(v[0]["block_steps"], v) for v in _by(members, lambda r: r["block_steps"]).values()],
                color, marker)
    _style_axes(ax, "4-digit, depth 6, rate 0.001: shared vs untied blocks\n(same FLOPs and updates)",
                "block-steps (compute)")
    ax.set_xscale("log")
    ax.legend(handles=[Line2D([], [], color="#2ca02c", marker="o", label="2 blocks x 3 loops"),
                       Line2D([], [], color="#d95f02", marker="D", label="6 blocks x 1 loop")],
              fontsize=7.5, loc="lower right")
    ax = axes[2]
    eight = _eight_digit(rows, include_isoflop=False)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    handles = []
    for color, (label, loops, member) in zip(palette, _eight_designs()):
        members = [r for r in eight if r["loops"] == loops and member(r)]
        narrow = [c for c in _by([r for r in members if r["width"] == 128],
                                 lambda r: r["lr"]).values()]
        wide = [c for c in _by([r for r in members if r["width"] == 256],
                               lambda r: r["lr"]).values()]
        for small in narrow:
            for big in wide:
                ax.plot([small[0]["parameters"], big[0]["parameters"]],
                        [statistics.fmean(r["primary"] for r in small),
                         statistics.fmean(r["primary"] for r in big)], color=color, linewidth=1.3)
                _series(ax, [(small[0]["parameters"], small)], color, "o", size=30)
                _series(ax, [(big[0]["parameters"], big)], color, "D", size=30)
        handles.append(Line2D([], [], color=color, label=f"{label}, {loops} loop{'s' * (loops > 1)}"))
    _style_axes(ax, "8-digit: width 128 vs 256", "stored parameters")
    ax.set_xscale("log")
    ax.legend(handles=handles, fontsize=7, loc="lower left")
    handles = [Line2D([], [], color="gray", marker="o", linestyle="", label="smaller model"),
               Line2D([], [], color="gray", marker="D", linestyle="", label="larger model")]
    handles += [Line2D([], [], color="gray", linestyle=LR_STYLE[lr],
                       label=f"2-block rate {lr:g}") for lr in (0.001, 0.003, 0.006)] + [HOLLOW]
    _legend(fig, handles, columns=6)
    fig.suptitle("Parameters: 6 vs 2 stored blocks (4-digit) and width 256 vs 128 (8-digit); "
                 "the sign differs by task and budget", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_representation(rows: list[dict], path: Path) -> None:
    """Answer format against compute, and against loops/blocks on unseen cascades."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
    ax = axes[0]
    base = [r for r in rows if r["digits"] == 4 and r["train_max_cascade"] == 20
            and r["schedule"] == "cosine" and r["blocks"] == 2 and r["loops"] == 1]
    colors = {"plain": "#7f7f7f", "carries": "#2ca02c", "reversed": "#1f77b4"}
    for (fmt, lr), cell in sorted(_by(base, lambda r: (r["answer_format"], r["lr"])).items()):
        _series(ax, [(v[0]["flops"], v) for v in _by(cell, lambda r: r["steps"]).values()],
                colors[fmt], "o", LR_STYLE[lr])
    _style_axes(ax, "4-digit, 2 blocks x 1 loop, trained on all cascades\n(cascades 2-3)",
                "estimated training FLOPs", "primary accuracy, %")
    ax.set_xscale("log")
    ax.legend(handles=[Line2D([], [], color=c, label=f) for f, c in colors.items()]
              + [Line2D([], [], color="gray", linestyle=LR_STYLE[0.003], label="plain rate 0.003"),
                 Line2D([], [], color="gray", linestyle=LR_STYLE[0.001], label="plain rate 0.001")],
              fontsize=7.5, loc="lower right")
    ax = axes[1]
    unseen = [r for r in rows if r["train_max_cascade"] <= 1]
    order = [("plain", 2, 1, "plain\n2x1"), ("plain", 2, 3, "plain\n2x3"), ("plain", 2, 6, "plain\n2x6"),
             ("plain", 6, 1, "plain\n6x1"), ("carries", 2, 1, "carries\n2x1"),
             ("reversed", 2, 1, "reversed\n2x1")]
    for position, (fmt, blocks, loops, _) in enumerate(order):
        cell = [r for r in unseen if (r["answer_format"], r["blocks"], r["loops"]) == (fmt, blocks, loops)]
        _series(ax, [(position, cell)], colors[fmt], "D" if blocks > 2 else "o", size=44)
    ax.set_xticks(range(len(order)), [label for *_, label in order], fontsize=8)
    _style_axes(ax, "Cascades 2-3 never seen in training (trained on cascades 0-1,\nabout 5.6e13 FLOPs)",
                "answer format and blocks x loops")
    fig.suptitle("Representation: written carries or reversed answers reach 100%, including on "
                 "cascades unseen in training", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)
