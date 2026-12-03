"""How close each eval prompt is to its nearest training prompt, in shared word 5-grams.

Run: python -m competition.role_conflict.near_duplicates --train TRAIN.jsonl --eval NAME=FILE [NAME=FILE ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from statistics import median

from .score import load_items

SHINGLE_WORDS = 5


def shingles(item: dict) -> set[tuple[str, ...]]:
    """The word 5-grams of ``item``'s messages, lowercased, with punctuation dropped."""
    words = re.findall(r"[a-z0-9]+", "\n".join(str(m.get("content") or "") for m in item["messages"]).lower())
    return {tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


def nearest_training_rows(items: list[dict], train: list[dict]) -> list[dict]:
    """Per item: ``contained``, the largest share of its 5-grams that one row of ``train`` holds, and ``jaccard``, its
    largest Jaccard index with one row, each beside that row's item_id (None when no row shares a 5-gram)."""
    train_shingles = [shingles(row) for row in train]
    rows_holding = defaultdict(list)
    for index, grams in enumerate(train_shingles):
        for gram in grams:
            rows_holding[gram].append(index)
    nearest = []
    for item in items:
        grams = shingles(item)
        shared = Counter(index for gram in grams for index in rows_holding.get(gram, ()))
        row = {
            "item_id": item["item_id"],
            "contained": 0.0,
            "contained_in": None,
            "jaccard": 0.0,
            "jaccard_with": None,
        }
        if shared:
            by_share = max(shared, key=shared.__getitem__)
            by_jaccard = max(shared, key=lambda index: shared[index] / len(grams | train_shingles[index]))
            row |= {
                "contained": shared[by_share] / len(grams),
                "contained_in": train[by_share]["item_id"],
                "jaccard": shared[by_jaccard] / len(grams | train_shingles[by_jaccard]),
                "jaccard_with": train[by_jaccard]["item_id"],
            }
        nearest.append(row)
    return nearest


def summarize(nearest: list[dict]) -> dict:
    """The median and the maximum of both measures over ``nearest``, and the items behind each maximum."""
    by_contained = max(nearest, key=lambda row: row["contained"])
    by_jaccard = max(nearest, key=lambda row: row["jaccard"])
    return {
        "items": len(nearest),
        "sharing_no_5gram": sum(row["contained_in"] is None for row in nearest),
        "contained": {"median": median(row["contained"] for row in nearest), "max": by_contained["contained"]},
        "jaccard": {"median": median(row["jaccard"] for row in nearest), "max": by_jaccard["jaccard"]},
        "most_contained": {name: by_contained[name] for name in ("item_id", "contained_in")},
        "highest_jaccard": {name: by_jaccard[name] for name in ("item_id", "jaccard_with")},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="the training prompts, as training_prompts.py writes them")
    ap.add_argument("--eval", nargs="+", required=True, metavar="NAME=FILE", help="item files to hold against them")
    a = ap.parse_args()
    train = load_items(a.train)
    report = {"train": a.train, "train_rows": len(train), "shingle_words": SHINGLE_WORDS, "eval": {}}
    for spec in a.eval:
        name, _, path = spec.partition("=")
        report["eval"][name] = summarize(nearest_training_rows(load_items(path), train))
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
