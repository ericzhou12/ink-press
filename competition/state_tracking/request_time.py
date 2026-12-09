"""Count correct replies by actual request time on the two archived layouts of the same dev sample."""

import argparse
import json
import sys
from bisect import bisect_right
from hashlib import sha256
from math import ceil
from statistics import mean, median

from .paired_readout import ARMS, DEV, FIELDS, FILES, SEEDS, index_rows, load, reference, verify_files

ROOT = DEV.parent / "paired-dev-1"
PINS = {
    ROOT / "sha256.json": "ba221f86c0f7ab26eadbfd19dc0deb346a7a1ab97b0e9002588218a8716e7f08",
    DEV / "manifest.json": "0227aacb08a60177c58cba5b5628d56bf8c4116a793afbb4cc368452da6ef767",
}


def layouts():
    for path, digest in PINS.items():
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Unexpected timing archive manifest")
    verify_files(ROOT, json.loads((ROOT / "sha256.json").read_bytes()), FILES)
    items = load(ROOT / "release/items.jsonl")
    paired, prior = [], []
    for arm, name in ARMS.items():
        now = index_rows(items, load(ROOT / arm / "replies.jsonl"))
        then, _ = reference(name, items)
        if any(now[k][f] != then[k][f] for k in now for f in FIELDS):
            raise ValueError("Layouts no longer replay identical outputs")
        paired.append(now)
        prior.append(then)
    return items, {"single_job": paired, "separate_jobs": prior}


def compare_times(release, adapter):
    """Compare sorted correct completion times, including ties at a deadline."""
    a, b = sorted(release), sorted(adapter)
    # For each k reached by the release, the adapter must reach k no later.
    margins = [x - y for x, y in zip(a, b, strict=False)]
    return {
        "correct": [len(a), len(b)],
        "by_second": {s: [bisect_right(a, s), bisect_right(b, s)] for s in (30, 45, 60, 75, 90)},
        "never_behind": len(b) >= len(a) and all(d >= 0 for d in margins),
        "smallest_matched_rank_margin_s": min(margins, default=None),
    }


def analyze(items, arms):
    expected = {i["item_id"]: i["expected"] for i in items}
    groups = {i["item_id"]: i["set_id"] for i in items}
    release, adapter = arms
    right = [
        {
            k: row["seconds"]
            for k, row in arm.items()
            if row["finish_reason"] == "stop" and (row["response"] or "").strip() == expected[k[0]]
        }
        for arm in arms
    ]

    def select(keys):
        return compare_times(*[[times[k] for k in keys if k in times] for times in right])

    all_keys = set(release)
    seconds = [[arm[k]["seconds"] for k in sorted(all_keys)] for arm in arms]
    totals = [sum(ts) for ts in seconds]
    tokens = [sum(r["completion_tokens"] for r in arm.values()) for arm in arms]
    saved = [x - y for x, y in zip(*seconds, strict=True)]
    return {
        "all": select(all_keys),
        "by_seed": {s: select({k for k in all_keys if k[1] == s}) for s in SEEDS},
        "without_set": {g: select({k for k in all_keys if groups[k[0]] != g}) for g in sorted(set(groups.values()))},
        "mean_s": [mean(ts) for ts in seconds],
        "p95_s": [sorted(ts)[ceil(0.95 * len(ts)) - 1] for ts in seconds],
        "ms_per_generated_token": [1000 * t / n for t, n in zip(totals, tokens, strict=True)],
        "mean_reduction": 1 - totals[1] / totals[0],
        "median_paired_saving_s": median(saved),
        "faster": sum(t > 0 for t in saved),
        "slower": sum(t < 0 for t in saved),
    }, [sorted(times.values()) for times in right]


def plot(data, path):
    import matplotlib.pyplot as plt  # noqa: PLC0415  optional figure only

    fig, ax = plt.subplots(figsize=(8.3, 4.5))
    fig.subplots_adjust(left=0.09, bottom=0.18, top=0.81, right=0.96)
    fig.text(0.09, 0.92, "How many correct replies were ready?", fontsize=17, weight="bold", color="#182f40")
    fig.text(0.09, 0.855, "180 paired attempts   /   one H200   /   requests timed individually", color="#465865")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dbe2e4")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors="#43535d")
    ax.set(xlim=(0, 150), ylim=(0, 184), yticks=range(0, 181, 30), xticks=range(0, 151, 15))
    ax.set_xlabel("Seconds since the start of each request", labelpad=9)
    ax.axvline(60, ls=":", color="#7e8a8f")
    for times, label, color, offset in zip(
        data, ("Release", "GRPO"), ("#99472c", "#006c63"), ((9, -20), (-71, -6)), strict=True
    ):
        n = bisect_right(times, 60)
        ax.step([0, *times, 150], [0, *range(1, len(times) + 1), len(times)], where="post", lw=2.5, color=color)
        ax.scatter([60], [n], color=color, s=38, zorder=3)
        ax.annotate(f"{label}  {n}", (60, n), xytext=offset, textcoords="offset points", color=color, weight="bold")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="FILE")
    args = parser.parse_args()
    items, data = layouts()
    results = {}
    for name, arms in data.items():
        results[name], times = analyze(items, arms)
        if args.plot and name == "single_job":
            plot(times, args.plot)
    sys.stdout.write(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
