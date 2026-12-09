"""After the independent grade, explain the effect of different denominators on visible words.

Run python -BS -m competition.state_tracking.ifeval_lengths for aggregate counts only.
An optional --plot FILE.png needs Matplotlib. No roster of instructions or grading code.
"""

import argparse
import json
import sys
from collections import Counter
from hashlib import sha256
from statistics import median

from .ifeval_pairs import ARMS, ROOT, audit, parse, status

PINS = {
    "receipt.json": "9f39eda15fe6d2751dc2196193d7dec19c29171187afe92d6a04d9d5f3715893",
    "readout.json": "6c21ec7776c614821e093b2887eec80ba8ffd50ad441f8a1abbbe09859f6e3b6",
}


def summarize(root=ROOT):
    for name, expected in PINS.items():
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Expected the original collection receipt and independent grade")
    report = parse((root / "readout.json").read_bytes())
    verified = audit(root, report)
    arms = []
    for name in ARMS:
        p = root / "grader" / f"{name}.jsonl"
        arms.append([parse(line) for line in p.read_bytes().splitlines()])
    matched, extra = [], []
    outcomes = Counter()
    for left, right in zip(*arms, strict=True):
        a, b = status(left), status(right)
        outcomes[a, b] += 1
        if (a, b) == ("normal", "normal"):
            matched.append(len(right["response"].split()) - len(left["response"].split()))
        elif (a, b) == ("cut_off", "normal"):
            extra.append(len(right["response"].split()))
    if set(outcomes) != {("normal", "normal"), ("cut_off", "normal"), ("cut_off", "cut_off")}:
        raise ValueError("Unexpected finish pattern for this archive")
    common = verified["both_normal"]
    words = common["visible_words"]
    combined = words["grpo_total"] + sum(extra)
    if (
        len(matched) != common["pairs"]
        or sum(matched) != words["grpo_total"] - words["release_total"]
        or combined / (len(matched) + len(extra)) != report["second"]["mean_visible_words"]
    ):
        raise ValueError("Visible word totals disagree")
    shifts = verified["by_failing_reply"]
    overview = {
        "normal_both": len(matched),
        "both_cut_off": outcomes["cut_off", "cut_off"],
        "normal_only_grpo": len(extra),
        "words_only_grpo_finished": sum(extra),
        "grpo_all_normal_words": combined,
        "on_shared_normal_prompts": {
            "release_met": report["first"]["met"],
            "grpo_met": report["second"]["met"] - shifts["cut_off"]["gained"],
            "net_word_change": sum(matched),
            "median_word_change": median(matched),
            "sum_five_largest_word_decreases": -sum(sorted(matched)[:5]),
            "net_word_change_omitting_one": [sum(matched) - max(matched), sum(matched) - min(matched)],
        },
    }
    return overview, sorted(matched)


def plot(deltas, path):
    import matplotlib.pyplot as plt  # noqa: PLC0415  optional figure only

    ink, teal, rust, grey = "#17303b", "#006e60", "#a74a1f", "#485d62"
    fig, ax = plt.subplots(figsize=(10.5, 5.1))
    fig.subplots_adjust(left=0.092, right=0.975, bottom=0.204, top=0.742)
    fig.text(0.03, 0.902, "How much shorter were the visible answers?", weight="bold", fontsize=20, color=ink)
    fig.text(
        0.032,
        0.827,
        "Change in words per answer after GRPO, ordered from largest decrease to largest increase",
        fontsize=11.4,
        color=grey,
    )
    ax.set_xlim(-1, len(deltas))
    ax.set_ylim(-357, 175)
    ax.set_yticks([-300, -200, -100, 0, 100], ["−300", "−200", "−100", "0", "+100"])
    ax.set_xticks([])
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dae3df", lw=0.75)
    ax.axhline(0, color=grey, lw=1)
    ax.tick_params(length=0, pad=8, labelsize=10, colors=grey)
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.bar(range(len(deltas)), deltas, color=[teal if v < 0 else rust for v in deltas], width=0.79)
    ax.scatter([i for i, v in enumerate(deltas) if v == 0], [0] * deltas.count(0), s=11, color=grey, zorder=3)
    ax.text(
        0.025,
        0.892,
        f"{sum(v < 0 for v in deltas)} shorter",
        color=teal,
        weight="bold",
        transform=ax.transAxes,
        fontsize=12,
    )
    ax.text(0.598, 0.892, f"{deltas.count(0)} tied", color=grey, weight="bold", transform=ax.transAxes, fontsize=11)
    ax.text(
        0.765,
        0.53,
        f"{sum(v > 0 for v in deltas)} longer",
        color=rust,
        weight="bold",
        transform=ax.transAxes,
        fontsize=12,
    )
    ax.text(
        0.255,
        0.202,
        f"Mean change    {sum(deltas) / len(deltas):.1f} words".replace("-", "−"),
        transform=ax.transAxes,
        color=ink,
        fontsize=12,
    )
    ax.text(
        0.255,
        0.135,
        f"Median change  {median(deltas)} words".replace("-", "−"),
        transform=ax.transAxes,
        color=ink,
        fontsize=12,
    )
    fig.text(
        0.032,
        0.091,
        "Each bar or dot represents one of the 73 IFEval prompts both models finished normally.",
        fontsize=10.4,
        color=grey,
    )
    fig.text(
        0.032,
        0.04,
        f"The five largest decreases account for {sum(deltas[:5]) / sum(deltas):.1%} of the net reduction. Word count does not measure quality.",
        fontsize=10.4,
        color=grey,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot")
    args = parser.parse_args()
    data, changes = summarize()
    sys.stdout.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
    if args.plot:
        plot(changes, args.plot)
