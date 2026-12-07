"""Screen the late-layer edit on a fixed development roster against four paired controls.

The bootstrap describes variability across question sets at one sampling seed.
Checkpoint identity and generation settings must be verified separately before scoring.
"""

import argparse
import json
import sys
from collections import defaultdict
from statistics import mean

from .budgets import CAPS, paired_credit_difference
from .generator import DEPTHS, LENGTH
from .paired_readout import index_rows
from .readout import grade, load

UNIFORM = ("matched", "half", "strong")
CONTROLS = ("original", *UNIFORM)
ARMS = ("late", *CONTROLS)


def _validate(items, arms, seeds):
    if tuple(seeds) != (0,) or type(seeds[0]) is not int or set(arms) != set(ARMS):
        raise ValueError("Expected all five weight comparisons at seed zero")
    groups = defaultdict(list)
    for item in items:
        if item["length"] != LENGTH or type(item["depth"]) is not int:
            raise ValueError("Unexpected list length or depth")
        groups[item["set_id"]].append(item["depth"])
    if len(groups) != 6 or any(tuple(sorted(depths)) != DEPTHS for depths in groups.values()):
        raise ValueError("Expected six complete development sets")
    if len({item["item_id"] for item in items}) != len(items):
        raise ValueError("Duplicate item IDs")
    indexed = {name: index_rows(items, arms[name], seeds=seeds) for name in ARMS}
    for key in indexed["late"]:
        if len({rows[key]["prompt_tokens"] for rows in indexed.values()}) != 1:
            raise ValueError(f"Different prompt lengths at {key}")
        for rows in indexed.values():
            row = rows[key]
            attempts = row.get("attempts")
            if attempts is not None and (type(attempts) is not int or attempts != 1):
                raise ValueError(f"Repeated request at {key}")
            if row.get("malformed") and row["response"] is not None:
                raise ValueError(f"Inconsistent malformed turn at {key}")
    return indexed


def compare(items, arms, *, seeds):
    """Return descriptive differences and a development screen. Incomplete requests invalidate the comparison."""
    indexed = _validate(items, arms, seeds)
    right = {a: {k for k, ok in grade(items, arms[a]).items() if ok} for a in ARMS}
    common = set.intersection(*right.values())
    sizes = {a: {k: r["completion_tokens"] for k, r in indexed[a].items()} for a in ARMS}
    units = {a: sum(CAPS[-1] - sizes[a][k] for k in right[a]) for a in ARMS}
    total = CAPS[-1] * len(items)
    metrics = {
        a: {
            "right": len(right[a]),
            "cutoffs": sum(r["finish_reason"] == "length" for r in arms[a]),
            "malformed": sum(bool(r.get("malformed")) for r in arms[a]),
            "mean_credit": units[a] / total,
            "mean_tokens": mean(sizes[a].values()),
            "mean_tokens_common_correct": mean(sizes[a][k] for k in common) if common else None,
        }
        for a in ARMS
    }

    def savings(control, keys):
        if not keys:
            return None
        return 1 - sum(sizes["late"][k] for k in keys) / sum(sizes[control][k] for k in keys)

    differences = {}
    for control in CONTROLS:
        both = right["late"] & right[control]
        differences[f"late_minus_{control}"] = {
            "credit": paired_credit_difference(items, arms[control], arms["late"], seeds),
            "gains": len(right["late"] - right[control]),
            "losses": len(right[control] - right["late"]),
            "both_correct": len(both),
            "token_savings": savings(control, indexed["late"]),
            "token_savings_both_correct": savings(control, both),
            "token_savings_common_correct": savings(control, common),
        }
    checks = {
        "credit_gain_at_least_0.02": 100 * (units["late"] - units["original"]) >= 2 * total,
        "no_net_accuracy_loss": len(right["late"]) >= len(right["original"]),
        "beats_all_uniform_controls": all(units["late"] > units[a] for a in UNIFORM),
    }
    return {
        "paired_items": len(items),
        "common_correct": len(common),
        "arms": metrics,
        "differences": differences,
        "screen_checks": checks,
        "screen_met": all(checks.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True)
    for arm in ARMS:
        parser.add_argument(f"--{arm}", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    report = compare(load(args.items), {a: load(getattr(args, a)) for a in ARMS}, seeds=args.seeds)
    sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
