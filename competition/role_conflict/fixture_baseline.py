"""Compare two saved FIX-BASE-1 reply files. Run with --direct FILE --minimal FILE."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .inventory_transfer import dev_items
from .paired_precision import read_jsonl, summarize
from .utility_controls import control_items, grade_response

SEEDS = (0, 1, 2)


def grade_rows(rows, items):
    grades = {}
    status = Counter()
    for row in rows:
        item_id, seed = row["item_id"], row["seed"]
        key = (item_id, seed)
        if item_id not in items or type(seed) is not int or seed not in SEEDS or key in grades:
            raise ValueError(f"Duplicate or unexpected item/seed: {key}")
        if "error" not in row:
            raise ValueError(f"Missing collector error field: {key}")
        value = None
        if row["error"] is not None:
            status["transport_errors"] += 1
        elif row.get("finish_reason") is None:
            status["missing_finish_reason"] += 1
        else:
            if "response" not in row:
                raise ValueError(f"Missing collector response field: {key}")
            value = grade_response(items[item_id], row)
            status["non_stop"] += row["finish_reason"] != "stop"
        grades[key] = value
    return grades, {
        "expected_rows": len(items) * len(SEEDS),
        "rows_present": len(grades),
        "rows_missing": len(items) * len(SEEDS) - len(grades),
        **{name: status[name] for name in ("transport_errors", "missing_finish_reason", "non_stop")},
    }


def outcome(grades, members, seed):
    values = [grades.get((item_id, seed)) for item_id in members]
    return None if None in values else all(values)


def compare(units, direct, minimal):
    counts = Counter()
    clusters = defaultdict(list)
    for cluster, members in units:
        for seed in SEEDS:
            left, right = outcome(direct, members, seed), outcome(minimal, members, seed)
            for name, score in (("direct", left), ("minimal", right)):
                if score is not None:
                    counts[f"{name}_available"] += 1
                    counts[f"{name}_all_available_correct"] += score
            if left is None or right is None:
                continue
            counts["matched"] += 1
            counts["direct_correct"] += left
            counts["minimal_correct"] += right
            counts["direct_only"] += left and not right
            counts["minimal_only"] += right and not left
            clusters[cluster].append(int(right) - int(left))

    expected = len(units) * len(SEEDS)
    report = {
        "expected": expected,
        "independent_items_or_inventories": len({cluster for cluster, _ in units}),
        **{
            key: counts[key]
            for key in (
                "matched",
                "direct_correct",
                "minimal_correct",
                "direct_only",
                "minimal_only",
                "direct_available",
                "minimal_available",
                "direct_all_available_correct",
                "minimal_all_available_correct",
            )
        },
    }
    # Do not let dropped calls or unequal weights silently change the pre-specified comparison.
    report["minimal_minus_direct"] = None
    report["paired_cluster_bootstrap_95pct"] = None
    if counts["matched"] == expected:
        diffs = {key: ("fixture", fmean(values)) for key, values in clusters.items()}
        stats = summarize(diffs)
        report["minimal_minus_direct"] = stats["mean_left_minus_right"]
        report["paired_cluster_bootstrap_95pct"] = stats["bootstrap_95pct_two_sided"]
    return report


def analyze(direct_rows, minimal_rows):
    inventory, utility = dev_items(), control_items()
    roster = {item["item_id"]: item for item in inventory + utility}
    direct, direct_status = grade_rows(direct_rows, roster)
    minimal, minimal_status = grade_rows(minimal_rows, roster)
    pairs = defaultdict(list)
    groups = defaultdict(list)
    for item in inventory:
        group = "switch_required" if item["switch_required"] else "agreement"
        pairs[group, item["base_id"], item["pair_id"]].append(item["item_id"])
    for (group, base_id, _), members in pairs.items():
        if len(members) != 2:
            raise ValueError(f"Inventory pair needs two members: {members}")
        groups[group].append((base_id, members))
    for item in utility:
        groups[item["family"]].append((item["item_id"], [item["item_id"]]))
    canonical = json.dumps(sorted(roster.values(), key=lambda item: item["item_id"]), sort_keys=True)
    return {
        "fixture_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "seeds": SEEDS,
        "conditions": {"direct": direct_status, "minimal": minimal_status},
        "comparisons": {group: compare(units, direct, minimal) for group, units in sorted(groups.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", type=Path, required=True, help="Hosted direct answer, 64-token cap.")
    parser.add_argument("--minimal", type=Path, required=True, help="Hosted minimal reasoning, 1,024-token cap.")
    args = parser.parse_args()
    report = analyze(read_jsonl(args.direct), read_jsonl(args.minimal))
    report["raw_file_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in vars(args).items()
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
