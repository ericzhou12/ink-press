"""Grade an eight-inventory, paired development diagnostic with two crossed text edits."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

from .fixture_baseline import SEEDS, grade_rows, outcome
from .inventory_attribution import attribution_items
from .paired_precision import read_jsonl, summarize

ORDERS = ("background_first", "selected_first")
LABELS = ("selected_field", "field")
BASELINE_SHA256 = "b20b77c1bfbfeb7ee7a017b9053fa9a35fef92b1e4610f36d9ca9ca8401abc31"


def contrast(outcomes, terms):
    by_inventory = defaultdict(list)
    cells = [outcomes[coordinates] for _, coordinates in terms]
    for key in sorted(cells[0]):
        values = [cell[key] for cell in cells]
        if None not in values:
            by_inventory[key[0]].append(sum(sign * value for (sign, _), value in zip(terms, values, strict=True)))
    matched = sum(len(values) for values in by_inventory.values())
    result = {
        "expected_pairs": len(cells[0]),
        "matched_pairs": matched,
        "estimate": None,
        "paired_cluster_bootstrap_95pct": None,
    }
    if matched == len(cells[0]):
        differences = {base: ("switch", fmean(values)) for base, values in by_inventory.items()}
        summary = summarize(differences)
        result.update(
            # Complete inventories all have three seeds. Sum the integer contrasts before division.
            estimate=sum(sum(values) for values in by_inventory.values()) / matched,
            paired_cluster_bootstrap_95pct=summary["bootstrap_95pct_two_sided"],
        )
    return result


def score(cached_rows, new_rows):
    items = attribution_items()
    original = {item["item_id"]: item for item in items if item["item_id"] == item["parent_item_id"]}
    variants = {item["item_id"]: item for item in items if item["item_id"] != item["parent_item_id"]}
    cached, cached_status = grade_rows((row for row in cached_rows if row["item_id"] in original), original)
    new, new_status = grade_rows(new_rows, variants)
    grades = cached | new
    members = defaultdict(dict)
    for item in items:
        members[item["request_order"], item["record_label"], item["base_id"]][item["source"]] = item["item_id"]
    bases = sorted({item["base_id"] for item in items})
    outcomes = {}
    cells = {order: {} for order in ORDERS}
    for order, label in product(ORDERS, LABELS):
        values = {}
        source_scores = defaultdict(list)
        for base, seed in product(bases, SEEDS):
            ids = members[order, label, base]
            if set(ids) != {"field", "note"}:
                raise ValueError("Each planned pair needs a field and a note member.")
            values[base, seed] = outcome(grades, ids.values(), seed)
            for source, item_id in ids.items():
                source_scores[source].append(grades.get((item_id, seed)))
        cells[order][label] = {
            "expected_pairs": len(values),
            "available_pairs": sum(value is not None for value in values.values()),
            "correct_pairs": sum(value is True for value in values.values()),
            **{
                f"{source}_correct": sum(value is True for value in scores) for source, scores in source_scores.items()
            },
            **{
                f"{source}_available": sum(value is not None for value in scores)
                for source, scores in source_scores.items()
            },
        }
        outcomes[order, label] = values
    bg, selected = ORDERS
    original_label, short_label = LABELS
    order_original = [(1, (selected, original_label)), (-1, (bg, original_label))]
    order_short = [(1, (selected, short_label)), (-1, (bg, short_label))]
    contrasts = {
        "order_with_selected_field": order_original,
        "order_with_field": order_short,
        "label_background_first": [(1, (bg, short_label)), (-1, (bg, original_label))],
        "label_selected_first": [(1, (selected, short_label)), (-1, (selected, original_label))],
        "interaction": order_short + [(-sign, coords) for sign, coords in order_original],
    }
    return {
        "cached": cached_status,
        "new": new_status,
        "seeds": SEEDS,
        "inventories": len(bases),
        "cells": cells,
        "contrasts": {name: contrast(outcomes, terms) for name, terms in contrasts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", required=True, type=Path, help="Original E1 transfer_direct.jsonl.")
    parser.add_argument("--new", required=True, type=Path, help="New replies with item_id, seed and final text.")
    args = parser.parse_args()
    if hashlib.sha256(args.cached.read_bytes()).hexdigest() != BASELINE_SHA256:
        parser.error("Cached file differs from the recorded E1 baseline.")
    report = score(read_jsonl(args.cached), read_jsonl(args.new))
    report["cached_sha256"] = BASELINE_SHA256
    report["new_sha256"] = hashlib.sha256(args.new.read_bytes()).hexdigest()
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
