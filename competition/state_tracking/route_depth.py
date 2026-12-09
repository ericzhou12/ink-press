"""Descriptive contrast of archived development replies at each route depth."""

import json
import sys
from collections import defaultdict
from statistics import mean

from .machine import depends_on
from .named_updates import archives
from .readout import interval_over_sets, is_right


def compare(items, release, adapter, seeds):
    by_depth = defaultdict(list)
    by_set = defaultdict(dict)
    for item in items:
        depth = item["depth"]
        if depth != len(depends_on(item["program"]["operations"], item["query"])):
            raise ValueError("Stored route depth changed")
        row = []
        for seed in seeds:
            key = item["item_id"], seed
            before, after = release[key], adapter[key]
            numbers = tuple(v["completion_tokens"] for v in (before, after))
            right = tuple(is_right(item, v) for v in (before, after))
            pair = (*numbers, *right)
            row.append(pair)
            by_depth[depth].append(pair)
        by_set[item["set_id"]][depth] = row

    def summarize(rows):
        first, second, good1, good2 = zip(*rows, strict=True)
        common = [(a, b) for a, b, ok1, ok2 in rows if ok1 and ok2]
        matched1, matched2 = map(sum, zip(*common, strict=True))
        return {
            "n": len(rows),
            "correct": [sum(good1), sum(good2)],
            "common_correct": len(common),
            "mean_generated": [round(mean(first), 2), round(mean(second), 2)],
            "percent_saved": round(100 * (sum(first) - sum(second)) / sum(first), 2),
            "percent_saved_common": round(100 * (matched1 - matched2) / matched1, 2),
        }

    def contrast(depths):
        a, b = map(mean, zip(*[(r[0], r[1]) for r in depths[1]], strict=True))
        c, d = map(mean, zip(*[(r[0], r[1]) for r in depths[10]], strict=True))
        return (c - d) - (a - b)

    gaps = {key: [contrast(depths)] for key, depths in by_set.items()}
    sample = [x[0] for x in gaps.values()]
    return {
        "depth": {k: summarize(by_depth[k]) for k in sorted(by_depth)},
        "deep_minus_shallow_saved_tokens": round(mean(sample), 2),
        "set_bootstrap_95_interval": [round(x, 2) for x in interval_over_sets(gaps)],
        "positive_of_sets": [sum(x > 0 for x in sample), len(sample)],
        "leave_one_set_out": [
            round(x, 2) for x in sorted(mean(sample[:i] + sample[i + 1 :]) for i in range(len(sample)))
        ],
    }


def audit():
    original, paired, _, new, arms = archives()
    return {
        "three_decoding_seeds": compare(original, paired["release"], paired["adapter"], [0, 1, 2]),
        "three_training_seeds": {
            name: compare(new, arms["release"], rows, [0]) for name, rows in arms.items() if name != "release"
        },
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), indent=2) + "\n")
