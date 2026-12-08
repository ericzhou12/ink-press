"""Compare the 282 prompts used for updates with the frozen dev and held-out rosters. No model outputs scored."""

import json
import sys
from collections import Counter
from itertools import permutations

from competition.role_conflict.near_duplicates import nearest_training_rows

from .generator import DEPTHS, generate
from .machine import depends_on
from .rank_direction import prepare
from .readout import load
from .weight_roster import RESULTS


def pattern(row, *, relevant):
    """Discard counts and amounts, preserve the query, and allow either ordering of each swap."""
    program, query = row["program"], row["query"]
    ops = program["operations"]
    if relevant:
        ops = [ops[i] for i in depends_on(ops, query)]
        if len(ops) != row["depth"]:
            raise ValueError("Incorrect dependency depth")

    def renamed(others):
        ids = {name: index for index, name in enumerate((query, *others))}
        result = []
        for op in ops:
            bins = tuple(ids[name] for name in op["bins"])
            if op["kind"] == "swap":
                bins = tuple(sorted(bins))
            result.append((op["kind"], bins))
        return tuple(result)

    return min(renamed(order) for order in permutations(program["start"].keys() - {query}))


def max_share(rows, train, *, user_only):
    def prompts(items):
        if not user_only:
            return items
        return [r | {"messages": [m for m in r["messages"] if m["role"] == "user"]} for r in items]

    return max(r["contained"] for r in nearest_training_rows(prompts(rows), prompts(train)))


def report():
    files, _ = prepare()
    fitted = {json.loads(line)["item_id"] for line in files["ordinary.jsonl"].splitlines()}
    train = [r for r in generate("train", 50, 0) if r["item_id"] in fitted]
    if len(train) != 282 or train != load(RESULTS / "pool-st-1/train_items.jsonl")[:282]:
        raise ValueError("Unexpected training roster")
    full = {pattern(r, relevant=False) for r in train}
    parts = {pattern(r, relevant=True) for r in train}
    output = {"training_questions": len(train)}
    for split, path in (("dev", "dev-eval-1"), ("heldout", "heldout-1")):
        rows = generate(split, 10, 0)
        if rows != load(RESULTS / path / "release/items.jsonl"):
            raise ValueError(f"Unexpected {split} roster")
        matches = Counter(r["depth"] for r in rows if pattern(r, relevant=True) in parts)
        output[split] = {
            "questions": len(rows),
            "max_word_5gram_share": max_share(rows, train, user_only=False),
            "max_user_only_word_5gram_share": max_share(rows, train, user_only=True),
            "full_pattern_matches": sum(pattern(r, relevant=False) in full for r in rows),
            "relevant_pattern_matches": sum(matches.values()),
            "by_depth": {depth: matches[depth] for depth in DEPTHS},
        }
    return output


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2) + "\n")
