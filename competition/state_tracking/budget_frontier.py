"""Recount correct completions at every budget in the archived DEV-EVAL-1 replies."""

import argparse
import json
import sys
from bisect import bisect_right
from itertools import groupby
from math import ceil
from pathlib import Path
from statistics import mean

from .budgets import CAPS
from .paired_readout import DEV, SEEDS, index_rows, verify_files
from .readout import is_right, load
from .shuffle_readout import ROSTER, digest

LIMIT = 768
SUPERVISED = ("e-sft-2", "c1-sft-2", "c2-sft-2")


def archive():
    manifest = json.loads((DEV / "manifest.json").read_text())
    hashes = manifest["sha256"] | manifest["seeds_1_and_2"]["sha256"]
    items = load(DEV / "release/items.jsonl")
    arms = {}
    for arm in ("release", "e-grpo-1", *SUPERVISED):
        arms[arm] = {}
        for suffix, seeds in (("", [0]), ("-s12", [1, 2])):
            if arm in SUPERVISED and suffix:
                continue
            name = arm + suffix
            verify_files(DEV, hashes, [f"{name}/{f}" for f in ("items.jsonl", "replies.jsonl", "report.json")])
            report = json.loads((DEV / name / "report.json").read_text())
            adapter = manifest["adapters"][arm]
            expected = f"/mnt/halo/state_tracking/checkpoints/{adapter}" if adapter else None
            if (
                digest(DEV / name / "items.jsonl") != ROSTER
                or report["adapter"] != expected
                or report["max_tokens"] != LIMIT
                or report["temperature"] != 0.7
                or report["extra_body"] != {"reasoning_effort": "minimal"}
                or report["seeds"] != seeds
            ):
                raise ValueError(f"Unexpected settings in {name}")
            arms[arm].update(index_rows(items, load(DEV / name / "replies.jsonl"), seeds=seeds))
    return {i["item_id"]: i for i in items}, arms


def frontier(items, rows, keys):
    """Each scheduled reply remains in the denominator even if it never finishes correctly."""
    lengths = sorted(rows[k]["completion_tokens"] for k in keys if is_right(items[k[0]], rows[k]))
    counts = [bisect_right(lengths, cap) for cap in range(LIMIT + 1)]
    target = ceil(95 * len(keys) / 100)
    return counts, {
        "correct_at_cap": {c: counts[c] for c in CAPS},
        "first_cap_95_percent": lengths[target - 1] if len(lengths) >= target else None,
        "mean_tokens": mean(rows[k]["completion_tokens"] for k in keys),
        "mean_seconds": mean(rows[k]["seconds"] for k in keys),
    }


def compare(items, base, grpo, keys):
    if any(base[k]["prompt_tokens"] != grpo[k]["prompt_tokens"] for k in keys):
        raise ValueError("Prompt sizes differ")
    left, ref = frontier(items, base, keys)
    right, rl = frontier(items, grpo, keys)
    changes = [y - x for x, y in zip(left, right, strict=True)]
    segments = []
    for sign, indices in groupby(range(LIMIT + 1), key=lambda c: (changes[c] > 0) - (changes[c] < 0)):
        caps = list(indices)
        segments.append([caps[0], caps[-1], {-1: "behind", 0: "tied", 1: "ahead"}[sign]])
    groups = {"both": [], "gain": [], "loss": [], "neither": []}
    for k in keys:
        before, after = (is_right(items[k[0]], d[k]) for d in (base, grpo))
        group = ("both" if before else "gain") if after else ("loss" if before else "neither")
        groups[group].append(k)
    units = {
        group: sum(
            (LIMIT - grpo[k]["completion_tokens"] if group in ("both", "gain") else 0)
            - (LIMIT - base[k]["completion_tokens"] if group in ("both", "loss") else 0)
            for k in members
        )
        for group, members in groups.items()
    }
    # A correct length L contributes to budgets L through 767. A stop at 768 adds no credit.
    if sum(units.values()) != sum(changes[:-1]):
        raise ValueError("Credit does not match the area between completion curves")
    return {
        "pairs": len(keys),
        "baseline": ref,
        "grpo": rl,
        "inclusive_thresholds_grpo_vs_baseline": segments,
        "outcomes": {group: len(members) for group, members in groups.items()},
        "credit_numerators": units,
        "credit_denominator": len(keys) * LIMIT,
        "joint_successes_shorter": sum(
            grpo[k]["completion_tokens"] < base[k]["completion_tokens"] for k in groups["both"]
        ),
        "faster": sum(grpo[k]["seconds"] < base[k]["seconds"] for k in keys),
    }


def leaders(items, arms, keys):
    """Inclusive integer ranges. Keep ties, including when no one succeeds."""
    curves = {name: frontier(items, rows, keys)[0] for name, rows in arms.items()}

    def best(cap):
        high = max(curve[cap] for curve in curves.values())
        return [name for name, curve in curves.items() if curve[cap] == high]

    intervals = []
    for names, group in groupby(range(LIMIT + 1), best):
        caps = list(group)
        intervals.append([caps[0], caps[-1], names])
    return intervals


def analyze(items, arms):
    base, rl = arms["release"], arms["e-grpo-1"]
    keys = [(uid, seed) for uid in items for seed in SEEDS]
    per_seed = {s: compare(items, base, rl, [k for k in keys if k[1] == s]) for s in SEEDS}
    zero = [k for k in keys if k[1] == 0]
    checks = {}
    unique_leads = {}
    for sid in sorted({item["set_id"] for item in items.values()}):
        inside = [k for k in keys if items[k[0]]["set_id"] == sid]
        outside = [k for k in keys if items[k[0]]["set_id"] != sid]
        unique_leads[sid] = [
            [lo, hi]
            for lo, hi, names in leaders(items, arms, [k for k in outside if k[1] == 0])
            if names == ["e-grpo-1"]
        ]
        inc = [frontier(items, arm, inside)[0][256] for arm in (base, rl)]
        (left, a), (right, b) = [frontier(items, arm, outside) for arm in (base, rl)]
        checks[sid] = {
            "within_set_gain_at_256": inc[1] - inc[0],
            "excluding_set_minimum_gain": min(y - x for x, y in zip(left, right, strict=True)),
            "excluding_set_95_percent_caps": [a["first_cap_95_percent"], b["first_cap_95_percent"]],
        }
    return {
        "release_comparison": compare(items, base, rl, keys),
        "release_by_seed": per_seed,
        "sft_comparison_seed_zero": compare(items, arms["e-sft-2"], rl, zero),
        "scratchpad_comparisons_seed_zero": {
            name: compare(items, arms[name], rl, zero) for name in ("c1-sft-2", "c2-sft-2")
        },
        "leaders_seed_zero": leaders(items, arms, zero),
        "sole_grpo_lead_excluding_set_seed_zero": unique_leads,
        "sensitivity_vs_release": checks,
    }


def plot(items, arms, dest):
    import matplotlib.pyplot as plt  # noqa: PLC0415  optional for the chart
    from matplotlib.ticker import PercentFormatter  # noqa: PLC0415

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    styles = {
        "e-grpo-1": ("Offline GRPO", "#007867", "-"),
        "release": ("Release", "#344769", "--"),
        "e-sft-2": ("Best-reply SFT", "#b65312", ":"),
        "c1-sft-2": ("Every step SFT", "#7645a8", "-."),
        "c2-sft-2": ("Every two steps SFT", "#346ba6", (0, (4, 2, 1, 2, 1, 2))),
    }
    for ax, seeds, title in zip(
        axes, (SEEDS, [0]), ("Three seeds · 180 attempts", "Seed 0 · 60 attempts"), strict=True
    ):
        keys = [(uid, s) for uid in items for s in seeds]
        for arm, (label, color, style) in styles.items():
            if arm in SUPERVISED and len(seeds) > 1:
                continue
            counts, _ = frontier(items, arms[arm], keys)
            ax.step(
                range(LIMIT + 1),
                [n / len(keys) for n in counts],
                where="post",
                color=color,
                linewidth=2.3,
                linestyle=style,
                label=label,
            )
            if len(seeds) == 3:
                point = 256, counts[256] / len(keys)
                ax.scatter(*point, color=color, edgecolor="white", linewidth=1, s=45, zorder=4)
                ax.annotate(
                    f"{counts[256]}/{len(keys)}",
                    xy=point,
                    xytext=(-10, 5) if arm == "e-grpo-1" else (12, -6),
                    textcoords="offset points",
                    ha="right" if arm == "e-grpo-1" else "left",
                    fontweight="bold",
                    color=color,
                )
        ax.axvline(256, color="#778496", lw=1, zorder=0)
        ax.set(xlim=(0, LIMIT), ylim=(0, 1.04), xticks=range(0, LIMIT + 1, 128), xlabel="Generated-token budget")
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", color="#e1e6eb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("Correct and finished within budget")
    fig.suptitle(
        "Inkling 2 Mini   /   State tracking on 60 development questions",
        x=0.08,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.08, bottom=0.20, top=0.79, wspace=0.13, right=0.98)
    fig.text(
        0.08,
        0.035,
        "Each run allowed 768 generated tokens. Curves count saved answers at each threshold. "
        "All three supervised adapters ran at seed 0 only.",
        color="#445369",
        fontsize=9,
    )
    fig.savefig(dest, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    roster, replies = archive()
    report = analyze(roster, replies)
    if args.plot:
        plot(roster, replies, args.plot)
    sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
