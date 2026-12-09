"""Bound how much selection among the three recorded draws can change the paired result."""

import argparse
import json
import sys
from statistics import mean, median

from .paired_readout import SEEDS
from .request_time import layouts

CAP = 768


def extremes(rows, expected):
    """Use all lengths, including mistakes, and separately give wrong or truncated replies zero credit."""
    tokens = [r["completion_tokens"] for r in rows]
    correct = [r["finish_reason"] == "stop" and (r["response"] or "").strip() == expected for r in rows]
    earned = [CAP - t if ok else 0 for t, ok in zip(tokens, correct, strict=True)]
    return min(tokens), max(tokens), min(earned), max(earned), sum(correct)


def questions(items, arms):
    release, adapter = arms
    records = []
    for item in items:
        key = item["item_id"]
        base, rl = [extremes([arm[key, s] for s in SEEDS], item["expected"]) for arm in (release, adapter)]
        records.append(
            {
                "group": item["set_id"],
                "base_min": base[0],
                "rl_max": rl[1],
                "gap": base[0] - rl[1],
                "base_best": base[3],
                "rl_worst": rl[2],
                "credit_gap_units": rl[2] - base[3],
                "all_correct": base[4] == rl[4] == len(SEEDS),
            }
        )
    return records


def summary(rows):
    if not rows:
        return {"questions": 0}
    base = sum(r["base_min"] for r in rows)
    rl = sum(r["rl_max"] for r in rows)
    gaps = [r["gap"] for r in rows]
    credits = [r["credit_gap_units"] for r in rows]
    return {
        "questions": len(rows),
        "strictly_shorter": sum(x > 0 for x in gaps),
        "gap_min_median_max": [min(gaps), median(gaps), max(gaps)],
        "generated_tokens": [base, rl],
        "min_saving_fraction": 1 - rl / base,
        "best_release_credit": mean(r["base_best"] for r in rows) / CAP,
        "worst_grpo_credit": mean(r["rl_worst"] for r in rows) / CAP,
        "min_credit_change": mean(credits) / CAP,
        "credit_wins_ties_losses": [sum(x > 0 for x in credits), credits.count(0), sum(x < 0 for x in credits)],
    }


def analyze(rows):
    return {
        "all": summary(rows),
        "all_six_correct": summary([r for r in rows if r["all_correct"]]),
        "by_set": {g: summary([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})},
    }


def plot(rows, path):
    import matplotlib.pyplot as plt  # noqa: PLC0415  optional figure only

    rows = sorted(rows, key=lambda r: r["gap"])
    gaps = [r["gap"] for r in rows]
    ink, green, rust = "#183144", "#006c63", "#a34c29"
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.subplots_adjust(top=0.78, bottom=0.17, left=0.09, right=0.96)
    fig.text(0.07, 0.90, "Even the longest GRPO reply was shorter", fontsize=17, weight="bold", color=ink)
    fig.text(0.07, 0.83, "Tokens saved per question   /   shortest original reply minus longest GRPO reply", color=ink)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce5e7", linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.bar(range(1, len(rows) + 1), gaps, width=0.78, color=[green if r["all_correct"] else rust for r in rows])
    ax.set(xlim=(0, 61), ylim=(0, 300), yticks=range(0, 301, 50), xticks=[1, 10, 20, 30, 40, 50, 60])
    ax.tick_params(length=0, pad=7, colors=ink)
    ax.set_xlabel("60 development questions, ordered by tokens saved", labelpad=10, color=ink)
    ax.axhline(median(gaps), ls=":", color=ink, lw=1.2)
    ax.text(0.9, median(gaps) + 9, f"Median  {median(gaps):g} tokens", color=ink)
    for y, ok, color, label in [
        (266, True, green, "All six replies correct"),
        (232, False, rust, "At least one miss"),
    ]:
        count = sum(r["all_correct"] == ok for r in rows)
        ax.scatter(1.5, y, marker="s", color=color, s=49)
        ax.text(3, y, f"{label}  ({count})", va="center", color=ink)
    ax.annotate(
        f"{min(gaps)} tokens", (1, min(gaps)), (2.5, 34), arrowprops={"arrowstyle": "-", "color": ink}, color=ink
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="PNG")
    args = parser.parse_args()
    items, jobs = layouts()  # Pins both manifests and requires identical outputs across layouts.
    rows = questions(items, jobs["single_job"])
    if args.plot:
        plot(rows, args.plot)
    sys.stdout.write(json.dumps(analyze(rows), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
