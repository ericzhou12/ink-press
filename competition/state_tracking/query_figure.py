"""Render a paired token plot from the released numerical measurements."""

import argparse
import json
from pathlib import Path

from . import query_readout as audit

ROOT = Path(__file__).parent / "results" / "query-switch-1"
BLUE, ORANGE, INK, SOFT, ERROR = "#166CC2", "#E96C25", "#142634", "#465966", "#A5213B"


def draw(destination):
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.lines import Line2D  # noqa: PLC0415

    rows = [json.loads(line) for line in (ROOT / "measurements.jsonl").read_text().splitlines()]
    report = json.loads((ROOT / "readout.json").read_bytes())
    overall = audit.totals(rows)
    if (
        overall != report["all"]
        or overall["grpo_shorter"] != len(rows)
        or any(not r["release"]["right"] for r in rows)
    ):
        raise ValueError("Check the figure title and legend against the measurements")
    fig = plt.figure(figsize=(10, 6.5), facecolor="white")
    fig.text(
        0.05, 0.926, f"The adapter used fewer tokens on all {len(rows)} prompts", size=19, weight="bold", color=INK
    )
    fig.text(
        0.05,
        0.876,
        "Each line joins two replies to the same question, sorted by the original reply’s length.",
        size=11,
        color=SOFT,
    )
    markers = [(BLUE, "o", "Original"), (ORANGE, "o", "GRPO correct"), (ERROR, "X", "GRPO incorrect")]
    keys = [Line2D([], [], marker=m, color=c, linestyle="none", markersize=8, label=s) for c, m, s in markers]
    fig.legend(
        handles=keys,
        loc="center left",
        bbox_to_anchor=(0.04, 0.812),
        ncol=3,
        frameon=False,
        handlelength=0.9,
        labelcolor=INK,
    )
    for left, key, title in ((0.05, "first", "Target listed first"), (0.54, "later", "Target listed later")):
        subset = sorted(
            (r for r in rows if (r["position"] == 1) == (key == "first")), key=lambda r: r["release"]["tokens"]
        )
        totals = audit.totals(subset)
        if totals != report[key]:
            raise ValueError("Position counts changed")
        n = len(subset)
        right = " → ".join(f"{totals[a]['right']}/{n}" for a in audit.ARMS)
        fig.text(left, 0.725, title, size=14, weight="bold", color=INK)
        fig.text(left, 0.682, f"{right} correct   ·   {totals['saving']:.1%} fewer tokens", size=11, color=SOFT)
        axis = fig.add_axes([left, 0.18, 0.415, 0.47])
        axis.set(xlim=(100, 700), ylim=(-1, n), yticks=[], xticks=range(100, 701, 100))
        axis.spines[:].set_visible(False)
        axis.tick_params(length=0, labelcolor=SOFT, labelsize=9, pad=6)
        axis.grid(axis="x", color="#E6EAED", linewidth=0.7)
        for i, r in enumerate(subset):
            original, adapter = (r[a]["tokens"] for a in audit.ARMS)
            axis.plot([adapter, original], [i, i], color="#B7C6D0", linewidth=1.4, zorder=2)
            axis.plot(original, i, marker="o", color=BLUE, ms=4.5, zorder=3)
            if r["grpo"]["right"]:
                axis.plot(adapter, i, marker="o", color=ORANGE, ms=4.5, zorder=3)
            else:
                axis.plot(adapter, i, marker="X", color=ERROR, ms=9, mec="white", mew=0.5, zorder=4)
        axis.set_xlabel("Generated tokens", color=SOFT, labelpad=7)
    pairs = report["solved_pairs"]
    label = f"Both questions correct within a starting order     Original {pairs['release']}/{pairs['n']}     GRPO {pairs['grpo']}/{pairs['n']}"
    fig.text(0.05, 0.035, label, size=10.5, color=INK, weight="bold")
    fig.savefig(destination, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    draw(parser.parse_args().destination)
