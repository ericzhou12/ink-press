"""Draw one figure for every measured comparison of the study, for the authors to choose from. Every value is
read from a readout under results/ or from the recorded replies. No number is typed here.

Run in an environment with Matplotlib: python -B -m competition.state_tracking.figure_gallery OUT
OUT must not exist. The index of the figures is written beside them as README.md.
"""

import argparse
import itertools
import json
import sys
import textwrap
from pathlib import Path

from .paired_replies import questions
from .writeup_numbers import NUMBERS, stored

RESULTS = Path(__file__).parent / "results"
RELEASE, ADAPTER, SUPERVISED, OTHER = "#257de0", "#f47230", "#00b894", "#9aa0a6"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
NAMES = {"release": "Base model", "adapter": "RL adapter", "supervised": "SFT adapter"}
COLORS = {"release": RELEASE, "adapter": ADAPTER, "supervised": SUPERVISED}
WIDE, TALL = (8.0, 4.5), (8.0, 6.4)
FIGURES = []
FAMILY = 6  # the first rows of the overviews are the trained task and harder versions of it


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def sheet() -> dict:
    """Every number of the numbers sheet at full precision, by claim and label."""
    return {(n.claim, n.label): stored(n.source) for n in NUMBERS}


def figure(name: str, title: str, source: str):
    """Register a drawing function under its file name, its title and the result files it reads."""

    def register(draw):
        FIGURES.append((name, title, source, draw))
        return draw

    return register


def canvas(plt, title: str, note: str, size=WIDE, panels=1, sharey=False):
    fig, axes = plt.subplots(1, panels, figsize=size, sharey=sharey)
    axes = [axes] if panels == 1 else list(axes)
    lines = textwrap.wrap(note, 96)
    height = size[1]
    fig.text(0.06, 1 - 0.2 / height, title, fontsize=15, fontweight="semibold", color=INK, ha="left", va="top")
    fig.text(
        0.06, 1 - 0.52 / height, "\n".join(lines), fontsize=10.5, color=SOFT, ha="left", va="top", linespacing=1.35
    )
    fig.subplots_adjust(
        left=0.06, right=0.97, top=1 - (0.98 + 0.2 * len(lines)) / height, bottom=0.6 / height, wspace=0.3
    )
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0, colors=SOFT, labelsize=10)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def measure(ax, text: str) -> None:
    """Name what an axis measures in small text above it, where a rotated axis label would be hard to read."""
    ax.set_title(text, fontsize=11, color=SOFT, loc="left", pad=8)


def grouped(ax, groups, series, values, *, top=None, form="{:,.0f}"):
    """Bars in groups: ``values[group][series]``, one colour a series, the value above each bar."""
    from matplotlib.patches import FancyBboxPatch  # noqa: PLC0415

    top = top or max(max(row) for row in values) * 1.18
    width = 0.8 / len(series)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_ylim(0, top)
    ax.set_xticks(range(len(groups)), groups)
    ax.yaxis.set_visible(False)
    ax.yaxis.grid(False)
    box = ax.get_window_extent()
    aspect = (top / box.height) / (len(groups) / box.width)
    for g, row in enumerate(values):
        for s, value in enumerate(row):
            x = g - 0.4 + width * s + width * 0.08
            ax.add_patch(
                FancyBboxPatch(
                    (x, -top),
                    width * 0.84,
                    value + top,
                    boxstyle="round,pad=0,rounding_size=0.05",
                    mutation_aspect=aspect,
                    linewidth=0,
                    facecolor=COLORS[series[s]],
                    clip_on=True,
                )
            )
            ax.text(
                x + width * 0.42,
                value + top * 0.02,
                form.format(value),
                ha="center",
                va="bottom",
                fontsize=11,
                color=INK,
            )
    ax.tick_params(axis="x", labelsize=10.5, colors=INK)


def bars(ax, labels, values, colors, *, texts=None, top=None, unit="", width=0.62):
    """Vertical bars from zero with rounded tops and the value written above each."""
    from matplotlib.patches import FancyBboxPatch  # noqa: PLC0415  Matplotlib is only present where figures are drawn

    top = top or max(values) * 1.18
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.set_ylim(0, top)
    ax.set_xticks(range(len(values)), labels)
    ax.yaxis.set_visible(False)
    ax.yaxis.grid(False)
    box = ax.get_window_extent()
    aspect = (top / box.height) / ((len(values)) / box.width)
    radius = 0.07
    for index, (value, color) in enumerate(zip(values, colors, strict=True)):
        if value > 0:
            ax.add_patch(
                FancyBboxPatch(
                    (index - width / 2, -top),
                    width,
                    value + top,
                    boxstyle=f"round,pad=0,rounding_size={radius}",
                    mutation_aspect=aspect,
                    linewidth=0,
                    facecolor=color,
                    clip_on=True,
                )
            )
        text = texts[index] if texts else f"{value:,.0f}{unit}"
        ax.text(index, value + top * 0.02, text, ha="center", va="bottom", fontsize=11, color=INK)
    ax.tick_params(axis="x", labelsize=10.5, colors=INK)


def legend(fig, keys):
    from matplotlib.lines import Line2D  # noqa: PLC0415

    handles = [Line2D([], [], marker="s", linestyle="", markersize=9, color=COLORS[k], label=NAMES[k]) for k in keys]
    fig.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.97, 0.97), ncol=len(keys), frameon=False, fontsize=10.5
    )


def switched() -> list[dict]:
    """The query-switch test, one row a prompt: where the asked bin is listed, and each model's grade and tokens."""
    rows = (RESULTS / "query-switch-1" / "measurements.jsonl").read_text().splitlines()
    return [json.loads(row) for row in rows]


def replies():
    """One row per development reply of the headline job: arm, question index, seed, tokens, seconds, right."""
    rows = []
    for index, question in enumerate(questions()):
        for seed, by_arm in question["replies"].items():
            for arm, reply in by_arm.items():
                rows.append(
                    (arm, index, int(seed), reply["tokens"], reply["seconds"], reply["right"], question["depth"])
                )
    return rows


@figure("01-headline", "Shorter replies on every attempt", "paired-dev-1/audit.json")
def headline(plt):
    pooled = read("paired-dev-1/audit.json")["pooled"]
    if pooled["shorter"] != pooled["paired"]["both_graded"]:
        raise ValueError("The RL adapter's reply is not the shorter one in every pair, so the title no longer holds")
    fig, axes = canvas(
        plt, headline.title, "60 development questions, three sampling seeds, 180 replies a model", panels=4
    )
    panels = (
        ("Mean credit", "mean_credit", "{:.3f}", 1.0),
        ("Tokens a reply", "mean_generated_tokens", "{:.0f}", None),
        ("Right of 180", "right_count", "{:.0f}", 210),
        ("Seconds a reply", "mean_seconds", "{:.1f}", None),
    )
    for ax, (label, key, form, top) in zip(axes, panels, strict=True):
        values = [pooled[arm][key] for arm in ("release", "adapter")]
        bars(ax, ["Base", "RL"], values, [RELEASE, ADAPTER], texts=[form.format(v) for v in values], top=top)
        ax.set_title(label, fontsize=11, color=SOFT, loc="left", pad=8)
    return fig


@figure("02-tokens-by-question", "Shorter replies on every question", "paired-dev-1 replies")
def by_question(plt):
    rows = replies()
    spans = {arm: {} for arm in ("release", "adapter")}
    for arm, index, _, tokens, *_ in rows:
        spans[arm].setdefault(index, []).append(tokens)
    order = sorted(spans["release"], key=lambda i: min(spans["release"][i]))
    fig, (ax,) = canvas(
        plt,
        by_question.title,
        "Each line spans the three replies to one of the 60 development questions, sorted by the base model's shortest",
    )
    for arm in ("release", "adapter"):
        for place, index in enumerate(order):
            low, high = min(spans[arm][index]), max(spans[arm][index])
            ax.plot([place, place], [low, high], color=COLORS[arm], linewidth=2.2, solid_capstyle="round")
    ax.axhline(768, color=SOFT, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.text(-0.5, 768 - 14, "768-token limit", ha="left", va="top", fontsize=9.5, color=SOFT)
    ax.set_xlim(-1, 60)
    ax.set_ylim(0, 820)
    ax.set_xticks([])
    ax.set_xlabel("60 questions", fontsize=10, color=SOFT)
    measure(ax, "Generated tokens")
    legend(fig, ("release", "adapter"))
    return fig


def cumulative(plt, title, note, column, limit, xlabel, marks):
    rows = replies()
    fig, (ax,) = canvas(plt, title, note)
    for arm in ("release", "adapter"):
        reached = sorted(row[column] for row in rows if row[0] == arm and row[5])
        xs = [0, *itertools.chain.from_iterable((v, v) for v in reached), limit]
        ys = [0, *itertools.chain.from_iterable((n, n + 1) for n in range(len(reached))), len(reached)]
        ax.plot(xs, ys, color=COLORS[arm], linewidth=2)
        ax.text(
            limit * 1.008,
            len(reached),
            f"{NAMES[arm]} {len(reached)}",
            color=COLORS[arm],
            fontsize=10.5,
            va="bottom" if arm == "adapter" else "top",
        )
        for mark in marks:
            count = sum(v <= mark for v in reached)
            ax.plot(
                [mark],
                [count],
                marker="o",
                markersize=7,
                color=COLORS[arm],
                markeredgecolor="white",
                markeredgewidth=1.5,
            )
            shift = (-limit * 0.012, 6) if arm == "adapter" else (limit * 0.014, -13)
            ax.text(
                mark + shift[0],
                count + shift[1],
                str(count),
                ha="right" if arm == "adapter" else "left",
                fontsize=10.5,
                color=INK,
            )
    for mark in marks:
        ax.axvline(mark, color=GRID, linewidth=0.8, zorder=0)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, 190)
    ax.set_xlabel(xlabel, fontsize=10, color=SOFT)
    measure(ax, "Right answers of 180")
    fig.subplots_adjust(right=0.86)
    return fig


@figure("03-right-within-tokens", "Right answers within a token budget", "paired-dev-1 replies")
def within_tokens(plt):
    return cumulative(
        plt,
        within_tokens.title,
        "180 development replies a model; a budget is applied after generation",
        3,
        768,
        "Generated tokens allowed",
        (256, 512),
    )


@figure("04-right-within-seconds", "Right answers within a time budget", "paired-dev-1 replies")
def within_seconds(plt):
    return cumulative(
        plt,
        within_seconds.title,
        "180 development replies a model, one request at a time on one H200",
        4,
        150,
        "Seconds allowed for the request",
        (60,),
    )


@figure("05-tokens-by-depth", "The saving holds at every depth", "paired-dev-1/route-depth.json")
def by_depth(plt):
    depth = read("paired-dev-1/route-depth.json")["three_decoding_seeds"]["depth"]
    keys = sorted(depth, key=int)
    fig, (ax,) = canvas(
        plt,
        by_depth.title,
        "Mean generated tokens by how many of the 12 updates the answer depends on; 30 replies a point",
    )
    for place, arm in enumerate(("release", "adapter")):
        values = [depth[k]["mean_generated"][place] for k in keys]
        ax.plot(
            range(len(keys)),
            values,
            color=COLORS[arm],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        for x, value in enumerate(values):
            ax.text(x, value + 14, f"{value:.0f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(len(keys)), keys)
    ax.set_ylim(0, 520)
    ax.set_xlabel("Updates the answer depends on", fontsize=10, color=SOFT)
    measure(ax, "Generated tokens")
    legend(fig, ("release", "adapter"))
    return fig


@figure("06-credit-by-sampling-seed", "The lead holds at each sampling seed", "paired-dev-1/audit.json")
def by_seed(plt):
    seeds = read("paired-dev-1/audit.json")["by_seed"]
    fig, (ax,) = canvas(plt, by_seed.title, "Mean credit on the 60 development questions at sampling seeds 0, 1 and 2")
    order = sorted(seeds)
    grouped(
        ax,
        [f"Sampling seed {seed}" for seed in order],
        ("release", "adapter"),
        [[seeds[seed][arm]["mean_credit"] for arm in ("release", "adapter")] for seed in order],
        top=1.0,
        form="{:.3f}",
    )
    legend(fig, ("release", "adapter"))
    return fig


@figure("07-held-out", "Held-out questions", "heldout-1/readout.json")
def held_out(plt):
    common = read("heldout-1/readout.json")["common_items"]
    arms = (("release", "release"), ("supervised", "sft"), ("adapter", "grpo"))
    fig, axes = canvas(
        plt, held_out.title, "The 54 held-out questions that all three models answered, one sampling seed", panels=2
    )
    names = [NAMES[a].replace(" adapter", "").replace(" model", "") for a, _ in arms]
    colors = [COLORS[a] for a, _ in arms]
    bars(axes[0], names, [common[k]["exact"] for _, k in arms], colors, top=64)
    axes[0].set_title("Right answers of 54", fontsize=11, color=SOFT, loc="left", pad=8)
    bars(axes[1], names, [common[k]["generated_tokens_mean"] for _, k in arms], colors)
    axes[1].set_title("Generated tokens a reply", fontsize=11, color=SOFT, loc="left", pad=8)
    return fig


@figure("08-without-training", "Lower reasoning effort does not give the saving", "effort-screen-2/readout.json")
def without_training(plt):
    runs = read("effort-screen-2/readout.json")["runs"]
    order = (
        ("release at minimal", "Base model\nminimal effort", RELEASE),
        ("release at 0.05", "Base model\neffort 0.05", RELEASE),
        ("release at 0.02", "Base model\neffort 0.02", RELEASE),
        ("e-grpo-1 at minimal", "RL adapter\nminimal effort", ADAPTER),
    )
    fig, (ax,) = canvas(
        plt,
        without_training.title,
        "Mean generated tokens on the 60 development questions at sampling seed 0; right answers of 60 under each bar",
    )
    values = [runs[key]["mean_generated_tokens"] for key, _, _ in order]
    labels = [f"{label}\n{round(runs[key]['right'] * runs[key]['graded'])} right" for key, label, _ in order]
    bars(ax, labels, values, [color for _, _, color in order])
    fig.subplots_adjust(bottom=0.2)
    return fig


@figure("09-reward-assignment", "The assignment of rewards sets the length", "rank-direction-1/readout.json")
def reward_assignment(plt):
    arms = read("rank-direction-1/readout.json")["arms"]
    order = (("ordinary", "Shortest\nfirst"), ("permuted", "Permuted"), ("reversed", "Reversed"))
    fig, axes = canvas(
        plt,
        reward_assignment.title,
        "Three runs at training seed 2 on the same replies and reward values, by which right reply earns the most; 60 development questions",
        panels=2,
    )
    labels = [label for _, label in order]
    bars(axes[0], labels, [arms[k]["mean_tokens"] for k, _ in order], [ADAPTER, OTHER, OTHER])
    axes[0].set_title("Generated tokens a reply", fontsize=11, color=SOFT, loc="left", pad=8)
    bars(axes[1], labels, [arms[k]["right"] for k, _ in order], [ADAPTER, OTHER, OTHER], top=70)
    axes[1].set_title("Right answers of 60", fontsize=11, color=SOFT, loc="left", pad=8)
    return fig


@figure(
    "10-reward-assignment-off-task", "The same holds off the task, on Reasoning Gym", "reward-transfer-1/readout.json"
)
def reward_off_task(plt):
    primary = read("reward-transfer-1/readout.json")["primary_100"]
    fig, axes = canvas(
        plt,
        reward_off_task.title,
        "The two seed-2 adapters on 100 Reasoning Gym questions, one sampling seed",
        panels=2,
    )
    labels = ["Shortest\nfirst", "Permuted"]
    bars(axes[0], labels, [primary["ordinary_tokens"], primary["permuted_tokens"]], [ADAPTER, OTHER])
    axes[0].set_title("Generated tokens a reply", fontsize=11, color=SOFT, loc="left", pad=8)
    bars(axes[1], labels, [primary["ordinary_right"], primary["permuted_right"]], [ADAPTER, OTHER], top=118)
    axes[1].set_title("Right answers of 100", fontsize=11, color=SOFT, loc="left", pad=8)
    return fig


@figure("11-training-seeds", "Three training seeds give a similar saving", "seed-stability-1/readout.json")
def training_seeds(plt):
    arms = read("seed-stability-1/readout.json")["arms"]
    order = (
        ("release", "Base model", RELEASE),
        ("seed0", "Training seed 0\nsubmitted", ADAPTER),
        ("seed2", "Training seed 2", ADAPTER),
        ("seed3", "Training seed 3", ADAPTER),
    )
    fig, (ax,) = canvas(
        plt,
        training_seeds.title,
        "Mean generated tokens on 36 new questions at sampling seed 0; every model is right on all 36",
    )
    values = [arms[key]["mean_tokens"] for key, _, _ in order]
    base = values[0]
    texts = [f"{values[0]:.0f}", *[f"{v:.0f}   −{100 * (1 - v / base):.0f}%" for v in values[1:]]]
    bars(ax, [label for _, label, _ in order], values, [color for _, _, color in order], texts=texts)
    return fig


@figure("12-training-seeds-by-set", "The saving on each set of new questions", "seed-stability-1/readout.json")
def seeds_by_set(plt):
    sets = read("seed-stability-1/readout.json")["descriptive_sets"]
    fig, (ax,) = canvas(
        plt,
        seeds_by_set.title,
        "Share of generated tokens saved against the base model on each of six sets of six new questions",
    )
    markers = {"seed0": "o", "seed2": "s", "seed3": "D"}
    for place, name in enumerate(sorted(sets)):
        for offset, seed in zip((-0.18, 0, 0.18), ("seed0", "seed2", "seed3"), strict=True):
            ax.plot(
                [place + offset],
                [100 * sets[name]["fraction_saved"][seed]],
                marker=markers[seed],
                markersize=9,
                color=ADAPTER,
                markeredgecolor="white",
                markeredgewidth=1.5,
                linestyle="",
            )
    from matplotlib.lines import Line2D  # noqa: PLC0415

    handles = [
        Line2D([], [], marker=m, linestyle="", markersize=8, color=ADAPTER, label=f"Training seed {s[-1]}")
        for s, m in markers.items()
    ]
    ax.legend(handles=handles, loc="lower right", ncol=3, frameon=False, fontsize=10.5)
    ax.set_xticks(range(len(sets)), [f"Set {n + 1}" for n in range(len(sets))])
    ax.set_ylim(0, 60)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    measure(ax, "Tokens saved against the base model")
    return fig


def benchmarks():
    """Each test as (name, replies a model, {arm: (right, mean generated tokens)}), the trained task's tests first.
    The development row is 60 questions at three sampling seeds; every other row is one reply a question."""
    s = sheet()
    audit = read("paired-dev-1/audit.json")["pooled"]
    held = read("heldout-1/readout.json")["common_items"]
    seeds = read("seed-stability-1/readout.json")["arms"]
    long = read("mit-length-1/readout.json")["pooled"]
    two = read("two-sources-1/independent_recount.json")
    asked = switched()
    gym = read("gym-transfer-1/readout.json")["primary_100"]
    sft = read("gym-sft-1/readout.json")["primary_100"]
    crux = read("crux-o-2/readout.json")["readout"]["arms"]
    math = read("math-guard-1/readout.json")
    ifeval = read("ifeval-1/readout.json")

    def both(arm):
        halves = [two[key][arm] for key in ("one_source", "two_sources")]
        return sum(h["replies_right"] for h in halves), sum(h["mean_generated_tokens"] for h in halves) / 2

    return [
        (
            "Development questions",
            180,
            {
                "release": (audit["release"]["right_count"], audit["release"]["mean_generated_tokens"]),
                "adapter": (audit["adapter"]["right_count"], audit["adapter"]["mean_generated_tokens"]),
            },
        ),
        (
            "Held-out questions",
            54,
            {
                "release": (held["release"]["exact"], held["release"]["generated_tokens_mean"]),
                "supervised": (held["sft"]["exact"], held["sft"]["generated_tokens_mean"]),
                "adapter": (held["grpo"]["exact"], held["grpo"]["generated_tokens_mean"]),
            },
        ),
        (
            "New questions",
            36,
            {
                "release": (seeds["release"]["correct"], seeds["release"]["mean_tokens"]),
                "adapter": (seeds["seed0"]["correct"], seeds["seed0"]["mean_tokens"]),
            },
        ),
        (
            "Lists of 24 steps",
            long["pairs"],
            {
                "release": (long["release"]["right"], long["release"]["mean_tokens"]),
                "adapter": (long["adapter"]["right"], long["adapter"]["mean_tokens"]),
            },
        ),
        (
            "Sum of two bins",
            two["one_source"]["replies"] + two["two_sources"]["replies"],
            {"release": both("release"), "adapter": both("adapter")},
        ),
        (
            "Asking about any bin",
            len(asked),
            {
                arm: (sum(row[key]["right"] for row in asked), sum(row[key]["tokens"] for row in asked) / len(asked))
                for arm, key in (("release", "release"), ("adapter", "grpo"))
            },
        ),
        (
            "Reasoning Gym",
            gym["questions"],
            {
                "release": (gym["release_right"], gym["release_tokens"]),
                "supervised": (sft["sft_right"], sft["sft_tokens"]),
                "adapter": (gym["adapter_right"], gym["adapter_tokens"]),
            },
        ),
        (
            "CRUXEval-O",
            crux["release"]["graded"],
            {
                "release": (crux["release"]["correct"], crux["release"]["generated_tokens"]),
                "adapter": (crux["grpo"]["correct"], crux["grpo"]["generated_tokens"]),
            },
        ),
        (
            "Math problems",
            math["release"]["all"]["graded"],
            {
                "release": (
                    round(math["release"]["all"]["right"] * 50),
                    math["release"]["all"]["mean_generated_tokens"],
                ),
                "adapter": (
                    round(math["e-grpo-1"]["all"]["right"] * 50),
                    math["e-grpo-1"]["all"]["mean_generated_tokens"],
                ),
            },
        ),
        (
            "IFEval prompts",
            ifeval["prompts"],
            {
                "release": (ifeval["first"]["met"], ifeval["first"]["mean_generated_tokens"]),
                "adapter": (ifeval["second"]["met"], ifeval["second"]["mean_generated_tokens"]),
            },
        ),
        (
            "Easy controls",
            100,
            {
                "release": (s[4, "easy controls: release, passed of 100"], None),
                "adapter": (s[4, "easy controls: adapter, passed of 100"], None),
            },
        ),
    ]


@figure("13-tokens-saved-every-test", "Fewer generated tokens on every test", "the readouts of each test")
def saved_everywhere(plt):
    rows = [(name, n, arms) for name, n, arms in benchmarks() if arms["release"][1] is not None]
    fig, (ax,) = canvas(
        plt,
        saved_everywhere.title,
        f"Share of generated tokens the RL adapter saves against the base model; the first {FAMILY} rows are the trained task and harder versions of it",
        size=TALL,
    )
    fig.subplots_adjust(left=0.27, top=0.83, bottom=0.08)
    for place, (name, n, arms) in enumerate(rows):
        saved = 100 * (1 - arms["adapter"][1] / arms["release"][1])
        y = len(rows) - 1 - place
        ax.barh([y], [saved], height=0.6, color=ADAPTER if place < FAMILY else "#f8a57c")
        ax.text(saved + 0.8, y, f"{saved:.0f}%", va="center", fontsize=11, color=INK)
        ax.text(-1.2, y + 0.12, name, va="center", ha="right", fontsize=11, color=INK)
        ax.text(
            -1.2,
            y - 0.22,
            f"{arms['release'][1]:.0f} to {arms['adapter'][1]:.0f} tokens, {n} replies",
            va="center",
            ha="right",
            fontsize=8.8,
            color=SOFT,
        )
    ax.set_xlim(0, 58)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(False)
    return fig


@figure("14-right-answers-every-test", "Right answers on every test", "the readouts of each test")
def right_everywhere(plt):
    rows = benchmarks()
    fig, (ax,) = canvas(
        plt, right_everywhere.title, "Share of replies that are right; counts beside each pair", size=TALL
    )
    fig.subplots_adjust(left=0.31, top=0.83, bottom=0.1)
    for place, (name, n, arms) in enumerate(rows):
        y = len(rows) - 1 - place
        shares = {arm: 100 * arms[arm][0] / n for arm in ("release", "adapter")}
        ax.plot(
            [shares["release"], shares["adapter"]], [y, y], color=GRID, linewidth=3, solid_capstyle="round", zorder=1
        )
        for arm, lift in (("release", 0.16), ("adapter", -0.16)):
            ax.plot(
                [shares[arm]],
                [y + lift],
                marker="o",
                markersize=9,
                color=COLORS[arm],
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=2,
            )
        ax.text(101.5, y, f"{arms['release'][0]} and {arms['adapter'][0]} of {n}", va="center", fontsize=10, color=INK)
        shown = "IFEval, every instruction met" if name == "IFEval prompts" else name
        ax.text(78.6, y, shown, va="center", ha="right", fontsize=11, color=INK)
    ax.set_xlim(79, 101)
    ax.set_xticks([80, 85, 90, 95, 100])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    fig.subplots_adjust(right=0.83)
    legend(fig, ("release", "adapter"))
    return fig


@figure("15-off-task-tokens", "Off the trained task", "gym-transfer-1, gym-sft-1, crux-o-2, math-guard-1")
def off_task(plt):
    rows = [row for row in benchmarks() if row[0] in ("Reasoning Gym", "CRUXEval-O", "Math problems")]
    fig, axes = canvas(
        plt,
        off_task.title,
        "Mean generated tokens a reply, one sampling seed each; the number of questions is in brackets",
        panels=3,
    )
    for ax, (name, n, arms) in zip(axes, rows, strict=True):
        keys = [k for k in ("release", "supervised", "adapter") if k in arms]
        labels = [NAMES[k].replace(" adapter", "").replace(" model", "") for k in keys]
        bars(ax, labels, [arms[k][1] for k in keys], [COLORS[k] for k in keys], top=800)
        ax.set_title(f"{name} ({n})", fontsize=11, color=SOFT, loc="left", pad=8)
        ax.tick_params(axis="x", labelsize=9.2)
    return fig


def primary_gym_tasks() -> tuple[list[str], dict]:
    """The ten Reasoning Gym tasks of the 100 primary questions, by the base model's mean tokens, and each task's
    readout. Raises ValueError when the ten do not add up to the readout of the 100."""
    data = read("gym-transfer-1/readout.json")
    tasks, apart = data["by_task"], data["apart_20"]
    aside = next(
        pair
        for pair in itertools.combinations(tasks, 2)
        if sum(tasks[t]["release_right"] for t in pair) == apart["release_right"]
        and sum(tasks[t]["adapter_right"] for t in pair) == apart["adapter_right"]
        and abs(sum(tasks[t]["release_tokens"] for t in pair) / 2 - apart["release_tokens"]) < 0.01
    )
    names = sorted((t for t in tasks if t not in aside), key=lambda t: tasks[t]["release_tokens"])
    primary = data["primary_100"]
    if (sum(tasks[t]["release_right"] for t in names), sum(tasks[t]["adapter_right"] for t in names)) != (
        primary["release_right"],
        primary["adapter_right"],
    ) or abs(sum(tasks[t]["release_tokens"] for t in names) / len(names) - primary["release_tokens"]) > 0.01:
        raise ValueError("The ten tasks drawn do not add up to the readout of the 100 questions")
    return names, tasks


@figure("16-reasoning-gym-by-task", "Reasoning Gym task by task", "gym-transfer-1/readout.json")
def gym_by_task(plt):
    names, tasks = primary_gym_tasks()
    fig, (ax,) = canvas(
        plt,
        gym_by_task.title,
        "Mean generated tokens on each of the ten tasks, ten questions a task; right answers of 10 at the right",
        size=TALL,
    )
    fig.subplots_adjust(left=0.24, right=0.84, top=0.83, bottom=0.1)
    limit = 100 * (max(max(tasks[t]["release_tokens"], tasks[t]["adapter_tokens"]) for t in names) // 100 + 1)
    for y, task in enumerate(names):
        row = tasks[task]
        ax.plot(
            [row["release_tokens"], row["adapter_tokens"]],
            [y, y],
            color=GRID,
            linewidth=3,
            solid_capstyle="round",
            zorder=1,
        )
        for arm in ("release", "adapter"):
            ax.plot(
                [row[f"{arm}_tokens"]],
                [y],
                marker="o",
                markersize=9,
                color=COLORS[arm],
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=2,
            )
        ax.text(
            -limit * 0.018, y, task.replace("_", " ").capitalize(), va="center", ha="right", fontsize=10.5, color=INK
        )
        ax.text(
            limit * 1.012, y, f"{row['release_right']} and {row['adapter_right']}", va="center", fontsize=10, color=INK
        )
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_yticks([])
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    ax.set_xlabel("Generated tokens", fontsize=10, color=SOFT)
    legend(fig, ("release", "adapter"))
    return fig


@figure("17-errors-a-caller-can-see", "Errors a caller can and cannot see", "gym-transfer-1, gym-sft-1")
def visible_errors(plt):
    gym = read("gym-transfer-1/readout.json")["primary_100"]
    sft = read("gym-sft-1/readout.json")["primary_100"]
    rows = (
        ("Base model", gym["release_cut_off"], gym["questions"] - gym["release_right"] - gym["release_cut_off"]),
        ("RL adapter", gym["adapter_cut_off"], gym["questions"] - gym["adapter_right"] - gym["adapter_cut_off"]),
        ("SFT adapter", sft["sft_cut_off"], sft["questions"] - sft["sft_right"] - sft["sft_cut_off"]),
    )
    fig, (ax,) = canvas(
        plt, visible_errors.title, "Wrong replies on 100 Reasoning Gym questions, by how the reply ended"
    )
    fig.subplots_adjust(left=0.24)
    for place, (name, cut, normal) in enumerate(rows):
        y = len(rows) - 1 - place
        ax.barh([y], [cut], height=0.56, color="#c9ced6")
        ax.barh([y], [normal], left=[cut + 0.04], height=0.56, color="#ec4647")
        if cut:
            ax.text(cut / 2, y, str(cut), ha="center", va="center", fontsize=11, color=INK)
        if normal:
            ax.text(cut + 0.04 + normal / 2, y, str(normal), ha="center", va="center", fontsize=11, color="white")
        ax.text(-0.12, y, name, ha="right", va="center", fontsize=11, color=INK)
    from matplotlib.patches import Patch  # noqa: PLC0415

    fig.legend(
        handles=[
            Patch(color="#c9ced6", label="Cut off at the token limit, which a caller can detect"),
            Patch(color="#ec4647", label="Ended normally with a wrong answer"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.81),
        frameon=False,
        fontsize=10,
    )
    ax.set_xlim(0, 6.2)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(False)
    return fig


@figure("18-lists-of-24-steps", "Lists of 24 steps, twice the trained length", "mit-length-1/readout.json")
def longer_lists(plt):
    data = read("mit-length-1/readout.json")
    depth = data["by_depth"]
    keys = sorted(depth, key=int)
    fig, axes = canvas(plt, longer_lists.title, "18 lists of 24 steps, one sampling seed", panels=2)
    pooled = data["pooled"]
    bars(
        axes[0],
        ["Base", "RL"],
        [pooled["release"]["right"], pooled["adapter"]["right"]],
        [RELEASE, ADAPTER],
        top=22,
    )
    axes[0].set_title("Right answers of 18", fontsize=11, color=SOFT, loc="left", pad=8)
    for arm in ("release", "adapter"):
        values = [depth[k][arm]["mean_tokens"] for k in keys]
        axes[1].plot(
            range(len(keys)),
            values,
            color=COLORS[arm],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )
        axes[1].text(
            len(keys) - 1 + 0.15, values[-1], NAMES[arm].split()[0], color=COLORS[arm], fontsize=10.5, va="center"
        )
    axes[1].set_xticks(range(len(keys)), keys)
    axes[1].set_xlim(-0.3, len(keys) - 1 + 1.1)
    axes[1].set_ylim(0, 800)
    axes[1].set_title("Generated tokens a reply", fontsize=11, color=SOFT, loc="left", pad=8)
    axes[1].set_xlabel("Updates the answer depends on", fontsize=10, color=SOFT)
    return fig


@figure("19-sum-of-two-bins", "Sum of two bins", "two-sources-1/independent_recount.json")
def two_bins(plt):
    data = read("two-sources-1/independent_recount.json")
    fig, axes = canvas(
        plt,
        two_bins.title,
        "80 questions, one sampling seed, by whether the two bins trace back to one starting count or to two",
        panels=2,
    )
    keys = (("one_source", "One starting count"), ("two_sources", "Two starting counts"))
    names = [name for _, name in keys]
    grouped(
        axes[0],
        names,
        ("release", "adapter"),
        [[data[k][arm]["replies_right"] for arm in ("release", "adapter")] for k, _ in keys],
        top=48,
    )
    measure(axes[0], "Right answers of 40")
    grouped(
        axes[1],
        names,
        ("release", "adapter"),
        [[data[k][arm]["mean_generated_tokens"] for arm in ("release", "adapter")] for k, _ in keys],
    )
    measure(axes[1], "Generated tokens a reply")
    legend(fig, ("release", "adapter"))
    return fig


@figure("20-ifeval-outcomes", "IFEval: prompts with every instruction met", "ifeval-1/readout.json")
def ifeval_outcomes(plt):
    data = read("ifeval-1/readout.json")
    kinds = (
        ("met", "Every instruction met", "#2e9e5b"),
        ("missed", "An instruction missed", "#ec4647"),
        ("cut_off", "Cut off at 2,048 tokens", "#c9ced6"),
    )
    fig, (ax,) = canvas(plt, ifeval_outcomes.title, "80 IFEval prompts at minimal reasoning effort, one sampling seed")
    fig.subplots_adjust(left=0.14)
    for place, (name, side) in enumerate((("Base model", "first"), ("RL adapter", "second"))):
        y = 1 - place
        left = 0
        for key, _, color in kinds:
            value = data[side]["by_status"][key]
            ax.barh([y], [value], left=[left + 0.15], height=0.5, color=color)
            ax.text(
                left + 0.15 + value / 2,
                y,
                str(value),
                ha="center",
                va="center",
                fontsize=11.5,
                color="white" if key != "cut_off" else INK,
            )
            left += value + 0.15
        ax.text(-1, y, name, ha="right", va="center", fontsize=11.5, color=INK)
    from matplotlib.patches import Patch  # noqa: PLC0415

    fig.legend(
        handles=[Patch(color=c, label=label) for _, label, c in kinds],
        loc="lower left",
        bbox_to_anchor=(0.14, 0.06),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    ax.set_xlim(0, 81)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(False)
    return fig


@figure("21-ifeval-by-instruction", "IFEval: single instructions by kind", "ifeval-1/readout.json")
def ifeval_kinds(plt):
    data = read("ifeval-1/readout.json")
    families = sorted(data["first"]["by_family"], key=lambda f: -data["first"]["by_family"][f]["asked"])
    plain = {
        "change_case": "Letter case",
        "combination": "Combined",
        "detectable_content": "Required content",
        "detectable_format": "Format",
        "keywords": "Keywords",
        "language": "Language",
        "length_constraints": "Length",
        "punctuation": "Punctuation",
        "startend": "Start or end",
    }
    fig, (ax,) = canvas(
        plt,
        ifeval_kinds.title,
        "Instructions followed of those asked, on the 80 IFEval prompts; the number asked is in brackets",
        size=TALL,
    )
    fig.subplots_adjust(left=0.24, right=0.86, top=0.83, bottom=0.1)
    for place, family in enumerate(families):
        y = len(families) - 1 - place
        asked = data["first"]["by_family"][family]["asked"]
        share = {
            arm: 100 * data[side]["by_family"][family]["followed"] / asked
            for arm, side in (("release", "first"), ("adapter", "second"))
        }
        ax.plot(
            [share["release"], share["adapter"]], [y, y], color=GRID, linewidth=3, solid_capstyle="round", zorder=1
        )
        for arm, lift in (("release", 0.16), ("adapter", -0.16)):
            ax.plot(
                [share[arm]],
                [y + lift],
                marker="o",
                markersize=9,
                color=COLORS[arm],
                markeredgecolor="white",
                markeredgewidth=1.5,
                zorder=2,
            )
        ax.text(48.5, y, f"{plain[family]} ({asked})", ha="right", va="center", fontsize=10.5, color=INK)
        ax.text(
            101.5,
            y,
            f"{data['first']['by_family'][family]['followed']} and {data['second']['by_family'][family]['followed']}",
            va="center",
            fontsize=10,
            color=INK,
        )
    ax.set_xlim(50, 101)
    ax.set_ylim(-0.6, len(families) - 0.4)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.yaxis.grid(False)
    legend(fig, ("release", "adapter"))
    return fig


@figure("22-answering-without-writing", "Answering without writing the steps", "silent-rl-1/readout.json")
def without_writing(plt):
    arms = read("silent-rl-1/readout.json")["arms"]
    order = (
        ("release", "Base model", RELEASE),
        ("sft", "Trained on answers, SFT", SUPERVISED),
        ("grpo", "Trained on answers, RL", "#6a4ce2"),
    )
    fig, (ax,) = canvas(
        plt,
        without_writing.title,
        "Share of direct answers that are right, by the number of updates in the chain; 100 answers a point",
    )
    lengths = sorted(arms["release"]["by_length"], key=int)
    for key, name, color in order:
        values = [100 * arms[key]["by_length"][k]["right"] for k in lengths]
        ax.plot(
            range(len(lengths)),
            values,
            color=color,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=name,
        )
    ax.axhline(50, color=SOFT, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.set_xlabel("Updates in the chain", fontsize=10, color=SOFT)
    ax.legend(loc="upper right", frameon=False, fontsize=10.5)
    return fig


@figure("23-written-steps", "Steps whose updated count is written", "written-updates/readout.json")
def written_steps(plt):
    arms = read("written-updates/readout.json")["heldout-1"]["first"]["arms"]
    order = (
        ("release", "Base model", RELEASE),
        ("e-sft-2", "SFT adapter", SUPERVISED),
        ("e-grpo-1", "RL adapter", ADAPTER),
    )
    fig, (ax,) = canvas(
        plt,
        written_steps.title,
        "Steps whose updated count appears in the reply, of the 648 steps of 54 held-out questions",
    )
    values = [arms[key]["all"]["hits"] for key, _, _ in order]
    bars(
        ax,
        [name for _, name, _ in order],
        values,
        [color for _, _, color in order],
        texts=[f"{v} of {arms['release']['all']['steps']}" for v in values],
        top=760,
    )
    return fig


@figure(
    "24-right-within-256-tokens",
    "Right within 256 tokens, beside SFT adapters",
    "dev-budget-frontier/summary.json",
)
def within_256(plt):
    s = sheet()
    order = (
        (
            "development seed 0, right within 256 of 60: best-reply supervised",
            "SFT on the\nbest sampled reply",
            SUPERVISED,
        ),
        ("development seed 0, right within 256 of 60: adapter", "RL adapter", ADAPTER),
        (
            "development seed 0, right within 256 of 60: scratchpad supervised",
            "SFT on scratchpads\na program wrote",
            OTHER,
        ),
    )
    fig, (ax,) = canvas(
        plt,
        within_256.title,
        "Right answers within 256 generated tokens on the 60 development questions at sampling seed 0",
    )
    bars(
        ax,
        [label for _, label, _ in order],
        [s[6, key] for key, _, _ in order],
        [color for _, _, color in order],
        top=70,
    )
    fig.subplots_adjust(bottom=0.17)
    return fig


@figure("25-new-arithmetic", "Arithmetic the training never showed", "arithmetic-transfer/readout.json")
def new_arithmetic(plt):
    row = read("arithmetic-transfer/readout.json")["heldout_vs_release"]["absent"]
    fig, axes = canvas(
        plt,
        new_arithmetic.title,
        f"The {row['matched']} held-out questions with a sequence of arithmetic no training question has, answered by both models",
        panels=2,
    )
    bars(axes[0], ["Base", "RL"], [row["comparison"]["right"], row["grpo"]["right"]], [RELEASE, ADAPTER], top=28)
    axes[0].set_title(f"Right answers of {row['matched']}", fontsize=11, color=SOFT, loc="left", pad=8)
    bars(
        axes[1],
        ["Base", "RL"],
        [row["comparison"]["mean_tokens"], row["grpo"]["mean_tokens"]],
        [RELEASE, ADAPTER],
    )
    axes[1].set_title("Generated tokens a reply", fontsize=11, color=SOFT, loc="left", pad=8)
    return fig


@figure(
    "26-merging-in-bf16",
    "A BF16 merge rounds most of the update away",
    "adapter-geometry/rounding.json, rounding-check.json",
)
def merging(plt):
    first = read("adapter-geometry/rounding.json")["groups"]["all"]
    check = read("adapter-geometry/rounding-check.json")["groups"]
    rows = (
        ("BF16, first sample", first["zero_fraction"], OTHER),
        ("BF16, second sample", check["all"]["zero_fraction"], OTHER),
        ("FP32, second sample", check["fp32_control"]["zero_fraction"], RELEASE),
    )
    fig, (ax,) = canvas(
        plt,
        merging.title,
        "Share of the RL adapter's changed weight entries that round back to the base value when a merge is stored; a simulation, no merged model was run",
    )
    values = [100 * value for _, value, _ in rows]
    bars(
        ax,
        [name for name, _, _ in rows],
        values,
        [color for _, _, color in rows],
        texts=[f"{v:.0f}%" if v >= 1 else f"{v:.3f}%" for v in values],
        top=100,
    )
    return fig


@figure("27-reproduction-time", "Time of the reproduction run", "cold-run/cold-run-1")
def reproduction(plt):
    root = RESULTS / "cold-run" / "cold-run-1"
    total = json.loads((root / "finished.json").read_text())["elapsed_seconds"]
    spent = {}
    for arm in ("release", "adapter"):
        rows = [json.loads(line) for line in (root / arm / "replies.jsonl").read_text().splitlines()]
        spent[arm] = sum(row["seconds"] for row in rows)
    parts = (
        ("Base model, 180 replies", spent["release"], RELEASE),
        ("RL adapter, 180 replies", spent["adapter"], ADAPTER),
        ("Download and two model loads", total - sum(spent.values()), OTHER),
    )
    fig, (ax,) = canvas(
        plt,
        reproduction.title,
        "One H200, from a fresh clone and an empty model cache; all 360 replies came out the same as in the headline job",
    )
    left = 0
    for name, seconds, color in parts:
        ax.barh([0], [seconds / 60], left=[left], height=0.5, color=color)
        label = f"{name}\n{seconds / 60:.0f} min"
        ax.text(
            left + seconds / 120,
            0.42 if seconds > 600 else -0.42,
            label,
            ha="center" if seconds > 600 else "right",
            va="bottom" if seconds > 600 else "top",
            fontsize=10.5,
            color=INK,
        )
        left += seconds / 60 + 0.6
    ax.set_xlim(0, left)
    ax.set_ylim(-1, 1.2)
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(False)
    return fig


@figure("28-draft-instruction", "One sentence asking for a short draft does not help", "probe-st-2/readout.json")
def draft_instruction(plt):
    row = read("probe-st-2/readout.json")["request_1"]["prompt_baseline"]
    fig, axes = canvas(
        plt,
        draft_instruction.title,
        "The hosted base model on 60 questions with and without one sentence asking for a minimal draft",
        panels=2,
    )
    labels = ["Plain prompt", "With the sentence"]
    bars(
        axes[0],
        labels,
        [row["mean_generated_tokens"]["plain_seed_0"], row["mean_generated_tokens"]["drafted"]],
        [RELEASE, OTHER],
    )
    measure(axes[0], "Generated tokens a reply")
    bars(
        axes[1],
        labels,
        [round(row[k]["right"] * row[k]["graded"]) for k in ("plain_seed_0", "drafted")],
        [RELEASE, OTHER],
        top=70,
    )
    measure(axes[1], "Right answers of 60")
    return fig


@figure(
    "29-where-the-saving-is", "The saving is in the text of the steps", "rank-direction-1 (numbers sheet, claim 7)"
)
def where_saved(plt):
    s = sheet()
    saved = s[7, "generated tokens saved over those pairs"]
    steps = s[7, "of which in the text after the step numbers"]
    fig, (ax,) = canvas(
        plt,
        where_saved.title,
        f"Generated tokens saved over {s[7, 'reward comparison: replies whose text could be compared']} pairs of replies, shortest-first against permuted rewards",
    )
    parts = (("In the text after the step numbers", steps, ADAPTER), ("Elsewhere in the reply", saved - steps, OTHER))
    left = 0
    for name, value, color in parts:
        ax.barh([0], [value], left=[left], height=0.5, color=color)
        ax.text(
            left + value / 2,
            0.42,
            f"{name}\n{value:,} tokens, {100 * value / saved:.0f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            color=INK,
        )
        left += value + saved * 0.004
    ax.set_xlim(0, left)
    ax.set_ylim(-1, 1.2)
    ax.set_yticks([])
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.yaxis.grid(False)
    return fig


@figure("30-scaling-the-update", "Scaling the RL adapter's update scales the saving", "weight-edit-1/readout.json")
def scaling(plt):
    arms = read("weight-edit-1/readout.json")["arms"]
    order = (
        ("half", "Update × 0.5", OTHER),
        ("original", "Submitted adapter", ADAPTER),
        ("matched", "Update × 1.09", OTHER),
        ("strong", "Update × 1.5", OTHER),
    )
    fig, (ax,) = canvas(
        plt,
        scaling.title,
        "Mean generated tokens on 36 new questions with the whole update scaled; every version is right on all 36",
    )
    bars(
        ax,
        [label for _, label, _ in order],
        [arms[key]["mean_tokens"] for key, _, _ in order],
        [color for _, _, color in order],
    )
    return fig


def asked_by_listing() -> tuple[list[str], list[list[int]], list[list[float]]]:
    """The query-switch test by where the asked bin is listed: the two groups' names, and for each group the
    right answers and the mean generated tokens of the base model and of the adapter."""
    rows = switched()
    groups = (
        ("Listed first", lambda row: row["position"] == 1),
        ("Listed later", lambda row: row["position"] > 1),
    )
    right, tokens = [], []
    for _, chosen in groups:
        part = [row for row in rows if chosen(row)]
        right.append([sum(row[key]["right"] for row in part) for key in ("release", "grpo")])
        tokens.append([sum(row[key]["tokens"] for row in part) / len(part) for key in ("release", "grpo")])
    names = [name for name, _ in groups]
    return names, right, tokens


@figure("31-asking-about-any-bin", "Asking about a bin listed later", "query-switch-1/measurements.jsonl")
def any_bin(plt):
    names, right, tokens = asked_by_listing()
    fig, axes = canvas(
        plt,
        any_bin.title,
        "By where the bin asked about is listed in the starting line: 36 questions each on 18 new histories, one sampling seed",
        panels=2,
    )
    grouped(axes[0], names, ("release", "adapter"), right, top=44)
    measure(axes[0], "Right answers of 36")
    grouped(axes[1], names, ("release", "adapter"), tokens)
    measure(axes[1], "Generated tokens a reply")
    legend(fig, ("release", "adapter"))
    return fig


@figure("32-direct-answers", "The base model answering without writing its steps", "probe-st-2/readout.json")
def direct_answers(plt):
    ladder = read("probe-st-2/readout.json")["request_2_ladder"]
    lengths = sorted(ladder, key=int)
    values = [100 * ladder[k]["right"] for k in lengths]
    fig, (ax,) = canvas(
        plt,
        direct_answers.title,
        "Share of direct answers that are right, by the number of updates in the chain; 50 chains at eight "
        "sampling seeds, 400 answers a point",
    )
    ax.plot(
        range(len(lengths)),
        values,
        color=RELEASE,
        linewidth=2,
        marker="o",
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=1.5,
    )
    for x, value in enumerate(values):
        ax.annotate(f"{value:.0f}%", (x, value), xytext=(7, 7), textcoords="offset points", ha="left", color=INK)
    ax.axhline(50, color=SOFT, linewidth=0.8, linestyle=(0, (4, 4)))
    ax.set_xticks(range(len(lengths)), lengths)
    ax.set_ylim(0, 112)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0f}%")
    ax.set_xlabel("Updates in the chain", fontsize=10, color=SOFT)
    return fig


def render(out: Path) -> None:
    """Write every figure as a PNG into the new folder ``out`` with an index of them."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    from matplotlib import font_manager  # noqa: PLC0415
    from matplotlib import pyplot as plt  # noqa: PLC0415

    present = {font.name for font in font_manager.fontManager.ttflist}
    family = [name for name in ("Inter", "Helvetica Neue", "Arial", "DejaVu Sans") if name in present]
    plt.rcParams.update(
        {"font.family": family, "axes.unicode_minus": False, "savefig.dpi": 220, "figure.facecolor": "white"}
    )
    out.mkdir(parents=True)
    index = [
        "# Figures",
        "",
        "Drawn by `python -B -m competition.state_tracking.figure_gallery OUT` from the result files. Blue is the",
        "base model, orange the RL adapter and green an SFT adapter in every figure.",
        "",
        "| File | Shows | Read from |",
        "|---|---|---|",
    ]
    for name, title, source, draw in FIGURES:
        draw.title = title
        fig = draw(plt)
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        index.append(f"| `{name}.png` | {title} | `{source}` |")
    (out / "README.md").write_text("\n".join(index) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    render(out)
    sys.stdout.write(f"{len(FIGURES)} figures -> {out}\n")


if __name__ == "__main__":
    main()
