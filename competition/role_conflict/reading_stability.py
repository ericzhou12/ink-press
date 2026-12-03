"""Grade source switching with and without a neutral mention, from one saved inventory reply file."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from .fixture_baseline import SEEDS, grade_rows
from .inventory_transfer import dev_items
from .paired_precision import read_jsonl

WORDINGS = ("selected_first", "background_first")
MENTIONS = {False: "without_mention", True: "with_mention"}
PAIR_OUTCOMES = {
    (True, True): "both",
    (True, False): "field_only",
    (False, True): "note_only",
    (False, False): "neither",
}
GROUP_OUTCOMES = {
    (True, True): "all_four_correct",
    (True, False): "only_without_mention",
    (False, True): "only_with_mention",
    (False, False): "neither_pair_correct",
}


def _counts(labels):
    return {"planned": 0, "incomplete": 0, **dict.fromkeys(labels.values(), 0)}


def _count(counts, labels, left, right):
    counts["planned"] += 1
    if left is None or right is None:
        counts["incomplete"] += 1
        return None
    counts[labels[left, right]] += 1
    return left and right


def analyze(rows):
    """Count matched groups per wording. A group is incomplete if any of its four grades is unavailable."""
    items = dev_items()
    grades, reply_status = grade_rows(rows, {item["item_id"]: item for item in items})
    records = defaultdict(dict)
    for item in items:
        if item["switch_required"]:
            members = records[item["base_id"], item["wording"]]
            members[item["neutral_mention"], item["source"]] = item["item_id"]

    by_wording = {
        wording: {
            "inventories": 0,
            "four_answers": _counts(GROUP_OUTCOMES),
            "source_pairs": {label: _counts(PAIR_OUTCOMES) for label in MENTIONS.values()},
        }
        for wording in WORDINGS
    }
    for (_, wording), members in records.items():
        report = by_wording[WORDINGS[wording]]
        report["inventories"] += 1
        for seed in SEEDS:
            pairs = []
            for mention, label in MENTIONS.items():
                field = grades.get((members[mention, "field"], seed))
                note = grades.get((members[mention, "note"], seed))
                pairs.append(_count(report["source_pairs"][label], PAIR_OUTCOMES, field, note))
            _count(report["four_answers"], GROUP_OUTCOMES, *pairs)
    return {"seeds": SEEDS, "inventory_reply_status": reply_status, "by_wording": by_wording}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replies", type=Path, help="One checkpoint's inventory-only collector JSONL (seeds 0, 1, 2).")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(analyze(read_jsonl(args.replies)), indent=2) + "\n")


if __name__ == "__main__":
    main()
