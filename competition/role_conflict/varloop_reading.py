"""Export passive reading prompts and grade saved, matched one-, two- and three-pass replies.

The grader checks the item IDs and seed, not the inference configuration. Before interpreting a loop contrast,
verify the checkpoint revision, actual pass count, rendering, decoding settings and input hash in each run log.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

from .fixture_baseline import grade_rows, outcome
from .inventory_transfer import dev_items
from .paired_precision import read_jsonl


def _items():
    return sorted((item for item in dev_items() if not item["neutral_mention"]), key=lambda item: item["item_id"])


def collector_items():
    """Return a stable, key-free roster. Only the messages need to be sent to the model."""
    return [{"item_id": item["item_id"], "messages": item["messages"]} for item in _items()]


def roster_bytes():
    lines = [json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":")) for item in collector_items()]
    return ("\n".join(lines) + "\n").encode("utf-8")


def _pairs(items):
    pairs = defaultdict(lambda: defaultdict(dict))
    for item in items:
        relation = "switch" if item["switch_required"] else "agreement"
        wording = ("selected_first", "background_first")[item["wording"]]
        members = pairs[f"{relation}/{wording}"][item["base_id"]]
        if item["source"] in members:
            raise ValueError("Duplicate source question in a pair.")
        members[item["source"]] = item["item_id"]
    if len(pairs) != 4 or any(len(group) != 8 for group in pairs.values()):
        raise ValueError("Expected eight inventories in each of four cells.")
    if any(set(members) != {"field", "note"} for group in pairs.values() for members in group.values()):
        raise ValueError("Each inventory and wording must have one question about each source.")
    return pairs


def _counts(values, correct_key):
    values = list(values)
    return {"planned": len(values), "available": len(values) - values.count(None), correct_key: values.count(True)}


def _contrast(low, high):
    observations = {key: {"one": low[key], "three": high[key]} for key in low}
    complete = [key for key in low if low[key] is not None and high[key] is not None]
    gains = [key for key in complete if high[key] and not low[key]]
    losses = [key for key in complete if low[key] and not high[key]]
    discordant = len(gains) + len(losses)
    estimate = sign_p = None
    if len(complete) == len(low):
        estimate = (len(gains) - len(losses)) / len(complete)
        tail = sum(comb(discordant, i) for i in range(min(len(gains), len(losses)) + 1))
        sign_p = min(1.0, 2 * tail / 2**discordant)
    return {
        "planned": len(low),
        "available_at_both": len(complete),
        "three_only": gains,
        "one_only": losses,
        "three_minus_one": estimate,
        "exact_two_sided_sign_p": sign_p,
        "by_inventory": observations,
    }


def analyze(one, two, three):
    """Summarize each pass count, the planned hard-phrase contrast and a paired wording interaction."""
    items = _items()
    roster = {item["item_id"]: item for item in items}
    pairs = _pairs(items)
    by_depth, scores = {}, {}
    for passes, rows in enumerate((one, two, three), 1):
        grades, status = grade_rows(rows, roster, seeds=(0,))
        cells = {}
        scores[passes] = {}
        for cell, group in sorted(pairs.items()):
            outcomes = {base: outcome(grades, ids.values(), 0) for base, ids in group.items()}
            scores[passes][cell] = outcomes
            cells[cell] = {
                **_counts(outcomes.values(), "joint_correct"),
                "by_requested_source": {
                    source: _counts((grades.get((members[source], 0)) for members in group.values()), "correct")
                    for source in ("field", "note")
                },
            }
        by_depth[passes] = {"reply_status": status, "cells": cells}
    hard, easy = "switch/background_first", "switch/selected_first"
    primary = _contrast(scores[1][hard], scores[3][hard])
    easy_contrast = _contrast(scores[1][easy], scores[3][easy])
    hard_delta, easy_delta = primary["three_minus_one"], easy_contrast["three_minus_one"]
    return {
        "collector_jsonl_sha256": hashlib.sha256(roster_bytes()).hexdigest(),
        "seed": 0,
        "by_depth": by_depth,
        "background_first_switch": primary,
        "switch_interaction_background_minus_selected": (
            hard_delta - easy_delta if hard_delta is not None and easy_delta is not None else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("generate", help="Write the 64 fixed prompts as UTF-8 JSONL.")
    grade = modes.add_parser("grade", help="Score three raw JSONL files after verifying their run metadata.")
    for depth in ("one", "two", "three"):
        grade.add_argument(f"--{depth}", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "generate":
        sys.stdout.buffer.write(roster_bytes())
    else:
        paths = (args.one, args.two, args.three)
        if len({path.resolve() for path in paths}) != 3:
            parser.error("Supply separate reply files for the three depths.")
        sys.stdout.write(json.dumps(analyze(*(read_jsonl(path) for path in paths)), indent=2) + "\n")


if __name__ == "__main__":
    main()
