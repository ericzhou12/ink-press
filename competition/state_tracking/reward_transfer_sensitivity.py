"""Secondary summaries from independently graded REWARD-TRANSFER-1 replies. No answer keys."""

import argparse
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from .gym_transfer_worker import REQUEST_SHA, unique_object, validate
from .reward_transfer_audit import audit

PRIMARY = frozenset(
    [
        "ab",
        "basic_arithmetic",
        "chain_sum",
        "count_bits",
        "decimal_chain_sum",
        "largest_island",
        "string_splitting",
        "spell_backward",
        "base_conversion",
        "binary_alternation",
    ]
)
SEPARATE = {"rotten_oranges", "course_schedule"}
LIMIT = 1536


def read(path):
    return [json.loads(line, object_pairs_hook=unique_object) for line in path.read_bytes().splitlines()]


def join(ids, replies, grades):
    if len(grades) != len(ids) or len(replies) != len(ids):
        raise ValueError("Incomplete graded panel")
    by_id = {g["item_id"]: g for g in grades}
    if set(by_id) != set(ids):
        raise ValueError("Unexpected or duplicated grade IDs")
    side = {}
    for uid, r in zip(ids, replies, strict=True):
        g = by_id[uid]
        task, right, n = g["task"], g["right"], r["completion_tokens"]
        if (
            uid != r["item_id"]
            or not uid.startswith(f"dev-gym-{task}-")
            or type(g["seed"]) is not int
            or type(r["seed"]) is not int
            or g["seed"] != 0
            or r["seed"] != 0
            or type(right) is not bool
            or type(n) is not int
            or not 1 <= n <= LIMIT
            or r["error"] is not None
            or r["finish_reason"] not in ("stop", "length")
            or (r["finish_reason"] == "length" and (n != LIMIT or right))
        ):
            raise ValueError("Reply and grade mismatch")
        side[uid] = (task, right, n)
    if Counter(v[0] for v in side.values()) != dict.fromkeys(PRIMARY | SEPARATE, 10):
        raise ValueError("Task counts changed")
    return side


def summarize(ordinary, permuted):
    """Charge mistakes the entire allowance to remove the incentive to fail early."""
    if ordinary.keys() != permuted.keys():
        raise ValueError("Expected paired IDs")
    by_task = {task: Counter() for task in sorted(PRIMARY)}
    for uid, (task, ok, n) in ordinary.items():
        other, baseline_ok, m = permuted[uid]
        if task != other:
            raise ValueError("Mismatched tasks")
        if task in SEPARATE:
            continue
        by_task[task].update(
            questions=1,
            observed=n - m,
            full_cost_on_error=(n if ok else LIMIT) - (m if baseline_ok else LIMIT),
            correct=int(ok) - int(baseline_ok),
            correct_by_768=int(ok and n <= 768) - int(baseline_ok and m <= 768),
        )
    if any(v["questions"] != 10 for v in by_task.values()):
        raise ValueError("Expected ten questions per primary task")

    def totals(excluded):
        return {
            k: sum(v[k] for task, v in by_task.items() if task not in excluded) for k in next(iter(by_task.values()))
        }

    omitted = [{"excluded": pair, **totals(pair)} for pair in combinations(by_task, 2)]
    return {"ordinary_minus_permuted": totals(()), "per_task": by_task, "omit_two": omitted}


def report(raw: Path, ordinary_grades: Path, permuted_grades: Path):
    audit(raw)
    ids = validate((raw / "inputs.jsonl").read_bytes(), REQUEST_SHA)
    return summarize(
        *(
            join(ids, read(raw / arm / "replies.jsonl"), read(p))
            for arm, p in (("ordinary", ordinary_grades), ("permuted", permuted_grades))
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "ordinary_grades", "permuted_grades"):
        parser.add_argument(name, type=Path)
    sys.stdout.write(json.dumps(report(**vars(parser.parse_args())), indent=2) + "\n")
