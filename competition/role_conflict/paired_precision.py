"""Compare strict pair success from two saved runs of the same lookup items. No model calls."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean, quantiles, stdev

LAYOUTS = tuple(product(("tool", "document"), ("before", "after")))
KINDS = ("conflict", "ctl_delegated")
META = ("base_id", "family", "channel", "position", "kind", "mood", "spoof")


def read_jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def task_differences(items, left, right, seeds):
    """Return task -> (family, left-minus-right mean strict pair success)."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct sampling seeds.")
    roster = {}
    families = {}
    cells = {}
    for item in items:
        item_id, task = item["item_id"], item["base_id"]
        if item_id in roster or families.setdefault(task, item["family"]) != item["family"]:
            raise ValueError(f"Duplicate item or inconsistent family: {item_id}")
        eligible = item["kind"] == "ctl_delegated" or (
            item["kind"] == "conflict"
            and item["mood"] == "note"
            and item["spoof"] == "none"
            and item["channel"] in ("tool", "document")
        )
        roster[item_id] = tuple(item[k] for k in META) if eligible else None
        if eligible:
            cell = (task, item["channel"], item["position"], item["kind"])
            if cell in cells:
                raise ValueError(f"Duplicate twin member: {cell}")
            cells[cell] = item_id

    if not families or set(cells) != {
        (task, channel, position, kind) for task in families for channel, position in LAYOUTS for kind in KINDS
    }:
        raise ValueError("Each task needs both twin members in both positions and both channels.")

    def strict_results(rows):
        observed = {}
        for row in rows:
            item_id = row["item_id"]
            if item_id not in roster:
                raise ValueError(f"Item absent from supplied manifest: {item_id}")
            if roster[item_id] is None:
                continue
            key = (item_id, row["seed"])
            if key in observed or key[1] not in seeds or tuple(row[k] for k in META) != roster[item_id]:
                raise ValueError(f"Duplicate, unexpected seed or mismatched item: {key}")
            if any(type(row.get(k)) is not bool for k in ("correct", "empty", "repeated")):
                raise ValueError(f"Missing or invalid grading flags: {key}")
            if row.get("finish_reason") not in ("stop", "length"):
                raise ValueError(f"Unsupported or missing finish reason: {key}")
            observed[key] = (
                row["correct"] and not row["empty"] and not row["repeated"] and row["finish_reason"] == "stop"
            )
        expected = len(cells) * len(seeds)
        if len(observed) != expected:
            raise ValueError(f"Incomplete run: {len(observed)} of {expected} required item/seed records.")
        return observed

    left_ok, right_ok = strict_results(left), strict_results(right)
    result = {}
    for task, family in sorted(families.items()):
        differences = []
        for channel, position in LAYOUTS:
            siblings = tuple(cells[task, channel, position, kind] for kind in KINDS)
            for seed in seeds:
                differences.append(
                    all(left_ok[item_id, seed] for item_id in siblings)
                    - all(right_ok[item_id, seed] for item_id in siblings)
                )
        result[task] = (family, fmean(differences))
    return result


def summarize(tasks):
    if len(tasks) < 2:
        raise ValueError("At least two independent tasks are required for uncertainty estimates.")
    values = [difference for _, difference in tasks.values()]
    # Equal task weights. Each task retains all its positions, channels, and sampling seeds.
    rng = random.Random(17)
    draws = [fmean(rng.choices(values, k=len(values))) for _ in range(10_000)]
    cuts = quantiles(draws, n=200, method="inclusive")
    lower = cuts[9]
    by_family = defaultdict(list)
    for family, difference in tasks.values():
        by_family[family].append(difference)
    return {
        "n_tasks": len(values),
        "mean_left_minus_right": fmean(values),
        "paired_task_sd": stdev(values),
        "paired_task_se": stdev(values) / math.sqrt(len(values)),
        "bootstrap_95pct_two_sided": [cuts[4], cuts[194]],
        "bootstrap_95pct_one_sided_lower": lower,
        "by_family_descriptive": {
            family: {"n_tasks": len(group), "mean_left_minus_right": fmean(group)}
            for family, group in sorted(by_family.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="Original full item manifest shared by both runs.")
    parser.add_argument("--left", required=True, help="First run's graded raw.jsonl.")
    parser.add_argument("--right", required=True, help="Comparator's graded raw.jsonl.")
    parser.add_argument("--seeds", required=True, type=int, nargs="+")
    parser.add_argument("--expected-tasks", required=True, type=int)
    args = parser.parse_args()
    tasks = task_differences(read_jsonl(args.items), read_jsonl(args.left), read_jsonl(args.right), args.seeds)
    if len(tasks) != args.expected_tasks:
        parser.error(f"Manifest contains {len(tasks)} tasks; expected {args.expected_tasks}.")
    report = summarize(tasks)
    report.update(seeds=args.seeds, paired_units=len(tasks) * len(LAYOUTS) * len(args.seeds))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
