"""Optional plot, with Matplotlib. Usage: python -m competition.state_tracking.plot_transfer_budgets FIGURE.png"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from .transfer_budgets import LIMIT, MATCHES, curves, panels


def plot(path):
    ink, green, red, gray = "#162f3b", "#006e60", "#aa431c", "#495f66"
    arms = panels()
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 7.8), sharex=True)
    fig.subplots_adjust(top=0.824, bottom=0.146, left=0.071, right=0.84, hspace=0.57)
    fig.text(0.032, 0.938, "When does shorter reasoning pay off?", fontsize=21, weight="bold", color=ink)
    fig.text(
        0.033,
        0.891,
        "Additional correct answers by each token threshold on 100 Reasoning Gym questions",
        fontsize=12,
        color=gray,
    )
    names = [
        "Rewarding short correct answers vs shuffling rewards",
        "Seed-0 GRPO vs release",
        "Seed-0 GRPO vs supervised training",
    ]
    for ax, (a, b), name in zip(axes, MATCHES, names, strict=True):
        left, right = [list(map(sum, zip(*curves(arms[k]).values(), strict=True))) for k in (a, b)]
        diff = [x - y for x, y in zip(left, right, strict=True)]
        budgets = range(LIMIT + 1)
        ax.set_title(name, color=ink, fontsize=12, loc="left", weight="bold", pad=8)
        ax.set_ylim(-4.1, 21.3)
        ax.set_xlim(0, LIMIT)
        ax.set_yticks([0, 10, 20], ["0", "+10", "+20"])
        ax.set_xticks(list(range(0, LIMIT + 1, 256)), ["0", "256", "512", "768", "1,024", "1,280", "1,536"])
        ax.tick_params(length=0, pad=7, labelsize=10, colors=gray)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", linewidth=0.7, color="#d3dedc")
        ax.axhline(0, color=gray, linewidth=0.8)
        for sign, color in ((1, green), (-1, red)):
            v = [n if sign * n >= 0 else 0 for n in diff]
            ax.fill_between(budgets, 0, v, step="post", color=color, alpha=0.16)
            ax.step(
                budgets, [x if x * sign > 0 else float("nan") for x in v], where="post", color=color, linewidth=1.65
            )
        ax.plot([512], [diff[512]], "o", color=green, markersize=5)
        ax.annotate(
            f"+{diff[512]} at 512",
            (512, diff[512]),
            (283, 18.5) if a == "ordinary" else (550, 17.9),
            fontsize=10.5,
            color=green,
            weight="bold",
            arrowprops={"arrowstyle": "-", "lw": 0.8, "color": green},
        )
        ax.text(1.025, 0.69, "At 1,536", transform=ax.transAxes, color=gray, fontsize=10)
        ax.text(
            1.025, 0.39, f"{left[-1]} vs {right[-1]}", transform=ax.transAxes, color=ink, weight="bold", fontsize=12
        )
    axes[-1].annotate(
        "SFT leads from 1,070",
        (1070, -1),
        (1125, 8.8),
        color=red,
        weight="bold",
        fontsize=10,
        arrowprops={"arrowstyle": "-", "lw": 0.9, "color": red},
    )
    fig.text(0.454, 0.074, "Generated tokens, including the final answer", fontsize=11, color=gray, ha="center")
    fig.text(
        0.033,
        0.018,
        "Saved replies at a 1,536-token limit. The top comparison used training seed 2. The entry used seed 0.",
        fontsize=10,
        color=gray,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
