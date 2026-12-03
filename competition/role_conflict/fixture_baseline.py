"""Compare saved replies on the inventory-transfer and utility controls. See --help for input modes."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from statistics import fmean

from .inventory_transfer import dev_items
from .paired_precision import read_jsonl, summarize
from .utility_controls import control_items, grade_response

SEEDS = (0, 1, 2)


def grade_rows(rows, items, seeds=SEEDS):
    grades = {}
    status = Counter()
    for row in rows:
        item_id, seed = row["item_id"], row["seed"]
        key = (item_id, seed)
        if item_id not in items or type(seed) is not int or seed not in seeds or key in grades:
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
        "expected_rows": len(items) * len(seeds),
        "rows_present": len(grades),
        "rows_missing": len(items) * len(seeds) - len(grades),
        **{name: status[name] for name in ("transport_errors", "missing_finish_reason", "non_stop")},
    }


def outcome(grades, members, seed):
    values = [grades.get((item_id, seed)) for item_id in members]
    return None if None in values else all(values)


def compare(units, reference, candidate, metric_names, seeds=SEEDS):
    ref, cand = metric_names
    counts = Counter()
    clusters = defaultdict(list)
    for cluster, members in units:
        for seed in seeds:
            left, right = outcome(reference, members, seed), outcome(candidate, members, seed)
            for name, score in ((ref, left), (cand, right)):
                if score is not None:
                    counts[f"{name}_available"] += 1
                    counts[f"{name}_all_available_correct"] += score
            if left is None or right is None:
                continue
            counts["matched"] += 1
            counts[f"{ref}_correct"] += left
            counts[f"{cand}_correct"] += right
            counts[f"{ref}_only"] += left and not right
            counts[f"{cand}_only"] += right and not left
            clusters[cluster].append(int(right) - int(left))

    expected = len(units) * len(seeds)
    report = {
        "expected": expected,
        "independent_items_or_inventories": len({cluster for cluster, _ in units}),
        "matched": counts["matched"],
        **{
            f"{name}_{metric}": counts[f"{name}_{metric}"]
            for name in metric_names
            for metric in ("correct", "only", "available", "all_available_correct")
        },
    }
    # Do not let dropped calls or unequal weights silently change the pre-specified comparison.
    difference = f"{cand}_minus_{ref}"
    report[difference] = None
    report["paired_cluster_bootstrap_95pct"] = None
    if counts["matched"] == expected:
        diffs = {key: ("fixture", fmean(values)) for key, values in clusters.items()}
        stats = summarize(diffs)
        report[difference] = stats["mean_left_minus_right"]
        report["paired_cluster_bootstrap_95pct"] = stats["bootstrap_95pct_two_sided"]
    return report


def _inventory_groups(inventory):
    pairs = defaultdict(list)
    groups = defaultdict(list)
    wording_groups = defaultdict(list)
    for item in inventory:
        group = "switch_required" if item["switch_required"] else "agreement"
        pairs[group, item["base_id"], item["pair_id"], item["wording"]].append(item["item_id"])
    for (group, base_id, _, wording), members in pairs.items():
        if len(members) != 2:
            raise ValueError(f"Inventory pair needs two members: {members}")
        groups[group].append((base_id, members))
        if group == "switch_required":
            wording_groups[("selected_first", "background_first")[wording]].append((base_id, members))
    return groups, wording_groups


def inventory_pair_summary(rows, seeds=SEEDS):
    """Count jointly correct pairs for one model. Each pair at one sampling seed is one planned observation."""
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct integer sampling seeds.")
    inventory = dev_items()
    grades, status = grade_rows(rows, {item["item_id"]: item for item in inventory}, seeds)
    groups, wording_groups = _inventory_groups(inventory)

    def counts(units):
        scores = [outcome(grades, members, seed) for _, members in units for seed in seeds]
        return {"planned": len(scores), "available": len(scores) - scores.count(None), "correct": scores.count(True)}

    return {
        "reply_status": status,
        "by_relation": {group: counts(units) for group, units in sorted(groups.items())},
        "switch_by_wording": {group: counts(units) for group, units in sorted(wording_groups.items())},
    }


def _analyze(reference_rows, candidate_rows, labels, metric_names):
    if any(not label.strip() for label in labels) or labels[0].strip() == labels[1].strip():
        raise ValueError("Supply distinct, nonempty condition labels.")
    inventory, utility = dev_items(), control_items()
    roster = {item["item_id"]: item for item in inventory + utility}
    reference, reference_status = grade_rows(reference_rows, roster)
    candidate, candidate_status = grade_rows(candidate_rows, roster)
    groups, wording_groups = _inventory_groups(inventory)
    for item in utility:
        groups[item["family"]].append((item["item_id"], [item["item_id"]]))
    canonical = json.dumps(sorted(roster.values(), key=lambda item: item["item_id"]), sort_keys=True)
    return {
        "fixture_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "seeds": SEEDS,
        "conditions": {labels[0]: reference_status, labels[1]: candidate_status},
        "comparisons": {
            group: compare(units, reference, candidate, metric_names) for group, units in sorted(groups.items())
        },
        "switch_by_wording": {
            group: compare(units, reference, candidate, metric_names)
            for group, units in sorted(wording_groups.items())
        },
    }


def analyze(direct_rows, minimal_rows):
    """Retain the original direct/minimal result names for the hosted baseline."""
    return _analyze(direct_rows, minimal_rows, ("direct", "minimal"), ("direct", "minimal"))


def compare_conditions(reference_rows, candidate_rows, *, reference_label, candidate_label):
    report = _analyze(reference_rows, candidate_rows, (reference_label, candidate_label), ("reference", "candidate"))
    report["reference_label"] = reference_label
    report["candidate_label"] = candidate_label
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--direct", type=Path, help="Original hosted direct-64 baseline.")
    mode.add_argument("--reference", type=Path, nargs="+", help="Reference reply files, combined or split by fixture.")
    parser.add_argument("--minimal", type=Path, help="Original hosted minimal-1024 baseline.")
    parser.add_argument(
        "--candidate", type=Path, nargs="+", help="Candidate reply files, combined or split by fixture."
    )
    parser.add_argument("--reference-label", help="Checkpoint, provider/stack, effort and cap of the reference.")
    parser.add_argument("--candidate-label", help="Checkpoint, provider/stack, effort and cap of the candidate.")
    args = parser.parse_args()
    if args.direct:
        if not args.minimal or any((args.reference_label, args.candidate_label, args.candidate)):
            parser.error("--direct requires --minimal and uses the original hosted baseline labels.")
        report = analyze(read_jsonl(args.direct), read_jsonl(args.minimal))
        report["raw_file_sha256"] = {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (("direct", args.direct), ("minimal", args.minimal))
        }
    else:
        if args.minimal or not all((args.candidate, args.reference_label, args.candidate_label)):
            parser.error("--reference requires --candidate, --reference-label and --candidate-label.")
        report = compare_conditions(
            chain.from_iterable(map(read_jsonl, args.reference)),
            chain.from_iterable(map(read_jsonl, args.candidate)),
            reference_label=args.reference_label,
            candidate_label=args.candidate_label,
        )
        report["raw_file_sha256"] = {
            label: {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
            for label, files in ((args.reference_label, args.reference), (args.candidate_label, args.candidate))
        }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
