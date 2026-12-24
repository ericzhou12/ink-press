"""Draw the README's two figures from the recorded results, each for a light and a dark page.

Run from the repository root with Matplotlib installed: python -B docs/figures.py
Every value comes from competition/state_tracking/results through the study's own readers. None is typed here.
"""

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patheffects import Normal, withStroke  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from competition.state_tracking.figure_gallery import FAMILY, benchmarks  # noqa: E402
from competition.state_tracking.paired_replies import questions, summary  # noqa: E402

OUT = Path(__file__).parent / "assets"
LIMIT = 768  # generated tokens allowed a reply
THEMES = {
    "light": {"page": "#ffffff", "ink": "#1f2328", "soft": "#59636e", "grid": "#d1d9e0"}
    | {"release": "#257de0", "adapter": "#f47230"},
    "dark": {"page": "#0d1117", "ink": "#f0f6fc", "soft": "#9198a1", "grid": "#3d444d"}
    | {"release": "#4a90e2", "adapter": "#e8672a"},
}
mpl.rcParams["font.family"] = ["Inter", "DejaVu Sans"]


def bare(ax, theme):
    ax.set_facecolor("none")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=theme["soft"], labelsize=10)


def replies(theme):
    """Every paired attempt as one column: the release's length behind, the adapter's in front."""
    pairs = [reply for row in questions() for reply in row["replies"].values()]
    pairs.sort(key=lambda pair: (pair["release"]["tokens"], pair["adapter"]["tokens"]))
    fig = plt.figure(figsize=(10, 4.9))

    totals = summary()
    n = len(pairs)
    columns = (
        ("generated tokens a reply", "tokens", "{:.0f}"),
        (f"right answers of {n}", "right", "{:.0f}"),
        ("mean credit, 0 to 1", "credit", "{:.2f}"),
    )
    for left, (label, key, form) in zip((0.065, 0.40, 0.715), columns, strict=True):
        before, after = (form.format(totals[arm][key]) for arm in ("release", "adapter"))
        fig.text(left, 0.895, f"{before} → {after}", fontsize=23, fontweight="semibold", color=theme["ink"])
        fig.text(left, 0.845, label, fontsize=11, color=theme["soft"])

    ax = fig.add_axes((0.065, 0.10, 0.915, 0.62))
    bare(ax, theme)
    xs = range(n)
    for arm in ("release", "adapter"):
        ax.bar(xs, [pair[arm]["tokens"] for pair in pairs], width=0.72, color=theme[arm], linewidth=0)
    for arm in ("release", "adapter"):
        wrong = [i for i, pair in enumerate(pairs) if not pair[arm]["right"]]
        ax.plot(wrong, [pairs[i][arm]["tokens"] + 26 for i in wrong], "x", color=theme["ink"], ms=5, mew=1.6)
        ax.lines[-1].set_path_effects([withStroke(linewidth=4, foreground=theme["page"]), Normal()])
    ax.axhline(LIMIT, color=theme["soft"], linewidth=0.9, linestyle=(0, (4, 3)))
    cut = sum(pair["release"]["cut_off"] for pair in pairs)
    note = f"{cut} release replies cut off at the {LIMIT}-token limit"
    ax.text(n - cut - 3, LIMIT + 12, note, fontsize=10, color=theme["soft"], ha="right", va="bottom")
    ax.set(xlim=(-1, n), ylim=(0, 850), xticks=[], yticks=[0, 200, 400, 600])
    ax.yaxis.grid(True, color=theme["grid"], linewidth=0.6)
    ax.set_axisbelow(True)

    keys = [Line2D([], [], marker="s", ls="", ms=9, color=theme[arm]) for arm in ("release", "adapter")]
    keys.append(Line2D([], [], marker="x", ls="", ms=6, mew=1.6, color=theme["ink"]))
    fig.legend(
        keys,
        ["release", "with the adapter", "wrong or cut off"],
        loc="upper left",
        bbox_to_anchor=(0.052, 0.80),
        ncols=3,
        frameon=False,
        fontsize=10.5,
        labelcolor=theme["ink"],
        handletextpad=0.3,
        columnspacing=1.6,
    )
    fig.text(
        0.065,
        0.035,
        f"Generated tokens of all {n} paired attempts, 60 questions at three sampling seeds, "
        "sorted by the release's length",
        fontsize=10.5,
        color=theme["soft"],
    )
    return fig


def every_test(theme):
    """Mean tokens of the release and the adapter on each test, with the right answers of both beside them."""
    rows = [(name, n, arms) for name, n, arms in benchmarks() if arms["release"][1] is not None]
    ys = [i + (1.1 if i >= FAMILY else 0) for i in range(len(rows))]
    fig = plt.figure(figsize=(10, 5.7))
    ax = fig.add_axes((0.215, 0.09, 0.49, 0.80))
    bare(ax, theme)
    side = ax.get_yaxis_transform()
    for y, (name, n, arms) in zip(ys, rows, strict=True):
        before, after = arms["release"], arms["adapter"]
        ax.plot([after[1], before[1]], [y, y], color=theme["grid"], linewidth=4, zorder=1)
        for arm, value in (("release", before[1]), ("adapter", after[1])):
            ax.plot(value, y, "o", ms=11, color=theme[arm], mec=theme["page"], mew=1.5, zorder=2)
        ax.text(after[1] - 17, y, f"{after[1]:.0f}", ha="right", va="center", fontsize=10.5, color=theme["ink"])
        ax.text(before[1] + 17, y, f"{before[1]:.0f}", ha="left", va="center", fontsize=10.5, color=theme["soft"])
        cells = ((-0.03, name, "right"), (1.13, f"{1 - after[1] / before[1]:.0%}", "center"))
        for x, text, align in cells:
            ax.text(x, y, text, transform=side, ha=align, va="center", fontsize=11.5, color=theme["ink"])
        right = f"{before[0]:.0f} → {after[0]:.0f}  of {n}"
        ax.text(1.55, y, right, transform=side, ha="right", va="center", fontsize=11.5, color=theme["ink"])
    top = -0.95
    ax.text(1.13, top, "saved", transform=side, ha="center", va="center", fontsize=10.5, color=theme["soft"])
    ax.text(1.55, top, "right answers", transform=side, ha="right", va="center", fontsize=10.5, color=theme["soft"])
    ax.text(-0.03, top, "trained task and variants", transform=side, ha="right", va="center", fontsize=10.5)
    ax.texts[-1].set_color(theme["soft"])
    gap = ys[FAMILY - 1] + 0.75
    ax.plot([-0.42, 1.55], [gap, gap], transform=side, color=theme["grid"], linewidth=0.9, clip_on=False)
    ax.text(-0.03, gap + 0.48, "other tasks", transform=side, ha="right", va="center", fontsize=10.5)
    ax.texts[-1].set_color(theme["soft"])
    ax.set(ylim=(ys[-1] + 0.6, -0.6), xlim=(150, 820), yticks=[], xticks=[200, 400, 600, 800])
    keys = [Line2D([], [], marker="o", ls="", ms=9, color=theme[arm]) for arm in ("adapter", "release")]
    fig.legend(
        keys,
        ["with the adapter", "release"],
        loc="upper left",
        bbox_to_anchor=(0.215, 1.0),
        ncols=2,
        frameon=False,
        fontsize=10.5,
        labelcolor=theme["ink"],
        handletextpad=0.2,
        columnspacing=1.4,
    )
    fig.text(0.46, 0.012, "mean generated tokens a reply", ha="center", fontsize=10.5, color=theme["soft"])
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    for mode, theme in THEMES.items():
        for name, draw in (("replies", replies), ("every-test", every_test)):
            fig = draw(theme)
            path = OUT / f"{name}-{mode}.png"
            fig.savefig(path, dpi=180, facecolor=theme["page"], metadata={"Software": None})
            plt.close(fig)
            sys.stdout.write(f"{path.relative_to(ROOT)}\n")


if __name__ == "__main__":
    main()
