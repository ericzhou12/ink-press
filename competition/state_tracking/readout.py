"""Grade collected replies to the bin items and read them out by depth: the share right, the output tokens, and
how many items drew both a right and a wrong answer across their samples.

Run: python -m competition.state_tracking.readout --items items.jsonl --replies NAME=replies.jsonl [NAME=...]
Replies come from competition.role_conflict.replies, one line per item and sampling seed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .generator import DEPTHS

GAP_NEEDED = 0.30  # reasoning must beat direct answers by this much, at two adjacent depths
MIXED_NEEDED = 0.30  # the share of items whose samples hold both a right and a wrong answer


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def is_right(item: dict, reply: dict) -> bool | None:
    """Whether ``reply`` states the item's number and nothing else. None for a failed request, which is missing
    data and no answer. A reply cut off at the token limit is wrong."""
    if reply.get("error"):
        return None
    text = reply.get("response")
    return isinstance(text, str) and text.strip() == item["expected"] and reply.get("finish_reason") != "length"


def by_depth(items: list[dict], replies: list[dict]) -> dict[int, dict]:
    """Per depth: items, graded replies, failed requests, the share of graded replies that are right, the mean
    output tokens of a graded reply, how many items have at least two graded replies, and how many of those hold
    both a right and a wrong one. A reply to an item the file does not hold raises."""
    known = {item["item_id"]: item for item in items}
    grades = defaultdict(list)
    tokens = defaultdict(list)
    failed = defaultdict(int)
    for reply in replies:
        item = known.get(reply["item_id"])
        if item is None:
            raise ValueError(f"a reply names {reply['item_id']!r}, which the item file does not hold")
        grade = is_right(item, reply)
        if grade is None:
            failed[item["depth"]] += 1
            continue
        grades[item["item_id"]].append(grade)
        if reply.get("completion_tokens") is not None:
            tokens[item["depth"]].append(reply["completion_tokens"])
    report = {}
    for depth in DEPTHS:
        ids = [item_id for item_id, item in known.items() if item["depth"] == depth]
        graded = [grade for item_id in ids for grade in grades[item_id]]
        sampled = [grades[item_id] for item_id in ids if len(grades[item_id]) >= 2]
        report[depth] = {
            "items": len(ids),
            "graded": len(graded),
            "failed": failed[depth],
            "right": mean(graded) if graded else None,
            "mean_output_tokens": mean(tokens[depth]) if tokens[depth] else None,
            "sampled_items": len(sampled),
            "mixed_items": sum(len(set(g)) == 2 for g in sampled),
        }
    return report


def verdict(direct: dict[int, dict], reasoned: dict[int, dict], sampled: dict[int, dict]) -> dict:
    """The rule of design.md: reasoning beats direct answers by GAP_NEEDED at two adjacent depths, and at least
    MIXED_NEEDED of the items with sampled direct answers are mixed. A depth with no graded reply on either side
    counts as no gap."""
    gaps = {}
    for depth in DEPTHS:
        a, b = direct[depth]["right"], reasoned[depth]["right"]
        gaps[depth] = None if a is None or b is None else b - a
    wide = [gaps[depth] is not None and gaps[depth] >= GAP_NEEDED for depth in DEPTHS]
    n_sampled = sum(sampled[depth]["sampled_items"] for depth in DEPTHS)
    mixed_share = sum(sampled[depth]["mixed_items"] for depth in DEPTHS) / n_sampled if n_sampled else None
    return {
        "gap_by_depth": gaps,
        "gap_at_two_adjacent_depths": any(first and second for first, second in zip(wide, wide[1:], strict=False)),
        "mixed_share": mixed_share,
        "enough_mixed": mixed_share is not None and mixed_share >= MIXED_NEEDED,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", nargs="+", required=True, metavar="NAME=FILE")
    a = ap.parse_args()
    items = load(a.items)
    report = {}
    for spec in a.replies:
        name, _, path = spec.partition("=")
        report[name] = by_depth(items, load(path))
    if {"direct", "reasoned", "sampled"} <= set(report):
        report["verdict"] = verdict(report["direct"], report["reasoned"], report["sampled"])
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
