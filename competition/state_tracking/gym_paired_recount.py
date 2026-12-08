"""Recount independently exported Gym verdicts without loading solutions or running any model.

python -BS -m competition.state_tracking.gym_paired_recount sft RAW SFT_GRADES
python -BS -m competition.state_tracking.gym_paired_recount reward RAW ORDINARY_GRADES PERMUTED_GRADES
"""

import argparse
import json
import sys
from pathlib import Path
from random import Random
from statistics import mean
from typing import NamedTuple

from . import gym_sft_worker as sft
from . import reward_transfer_audit as reward
from .gym_transfer_worker import REQUEST_SHA, validate
from .reward_transfer_sensitivity import PRIMARY, SEPARATE, join, read

SFT_REVISION = "99f3bcaf30ff645c9ebe6971d4726ac4d525187d"
GRPO_GRADES_SHA = "3c47e0b4ec0749943891d4b9645b00ccd6b04472f28021a515f9376378c5b542"


class Outcome(NamedTuple):
    task: str
    right: bool
    tokens: int
    cutoff: bool


def side(ids, replies, grades):
    checked = join(ids, replies, grades)
    return {r["item_id"]: Outcome(*checked[r["item_id"]], r["finish_reason"] == "length") for r in replies}


def describe(rows, tasks):
    pairs = [(a, b) for a, b in rows if a.task in tasks]
    shared = [a.tokens - b.tokens for a, b in pairs if a.right and b.right]

    def counts(arm, other):
        outcomes = [p[arm] for p in pairs]
        wins = [p[other] for p in pairs if p[arm].right and not p[other].right]
        return {
            "correct": sum(x.right for x in outcomes),
            "tokens": sum(x.tokens for x in outcomes),
            "cutoffs": sum(x.cutoff for x in outcomes),
            "only_this_arm_right": len(wins),
            "against_cutoff": sum(x.cutoff for x in wins),
            "against_normal_error": sum(not x.cutoff for x in wins),
        }

    return {
        "n": len(pairs),
        "first": counts(0, 1),
        "second": counts(1, 0),
        "both_wrong": sum(not a.right and not b.right for a, b in pairs),
        "both_right": len(shared),
        "mean_delta_both_right": mean(shared) if shared else None,
        "mean_delta": mean(a.tokens - b.tokens for a, b in pairs),
    }


def recount(first, second, *, reward_study):
    if first.keys() != second.keys() or any(first[k].task != second[k].task for k in first):
        raise ValueError("Unpaired questions")
    rows = [(first[k], second[k]) for k in sorted(first)]
    primary = describe(rows, PRIMARY)
    changes = [a.tokens - b.tokens for a, b in rows if a.task in PRIMARY]
    if len(changes) != 100:
        raise ValueError("Expected 100 primary questions")
    rng = Random(0)
    means = sorted(sum(rng.choices(changes, k=100)) / 100 for _ in range(2000))
    primary["interval"] = [means[50], means[1949]]
    primary["accuracy_guard"] = primary["first"]["correct"] >= primary["second"]["correct"] - 2
    primary["passed"] = means[1949] < 0 and primary["accuracy_guard"]
    if reward_study:
        primary["correct_by_768"] = [
            sum(x.task in PRIMARY and x.right and x.tokens <= 768 for x in arm.values()) for arm in (first, second)
        ]
    return {
        "first_minus_second": ["ordinary", "permuted"] if reward_study else ["grpo", "sft"],
        "primary": primary,
        "omit_binary_alternation_and_string_splitting": describe(
            rows, PRIMARY - {"binary_alternation", "string_splitting"}
        ),
        "separate_controls": describe(rows, SEPARATE),
        "tasks": {task: describe(rows, {task}) for task in sorted(PRIMARY | SEPARATE)},
    }


def report(raw, study, grades):
    if study == "sft" and len(grades) == 1:
        verified = sft.audit(raw, SFT_REVISION)
        original = sft.GRPO_RAW.parent / "grades_grpo.jsonl"
        if sft.sha256(original) != GRPO_GRADES_SHA:
            raise ValueError("Archived GRPO grades changed")
        sources = [(sft.GRPO_RAW / "grpo/replies.jsonl", original), (raw / sft.REPLIES, grades[0])]
    elif study == "reward" and len(grades) == 2:
        verified = reward.audit(raw)
        sources = [(raw / arm / "replies.jsonl", g) for arm, g in zip(reward.ARMS, grades, strict=True)]
    else:
        raise ValueError("Supply SFT grades only, or ordinary then permuted grades")
    ids = validate((raw / "inputs.jsonl").read_bytes(), REQUEST_SHA)
    arms = [side(ids, read(replies), read(g)) for replies, g in sources]
    return {
        "replies_sha256": verified["replies_sha256"],
        "grade_sha256_in_order": [sft.sha256(g) for _, g in sources],
        **recount(*arms, reward_study=study == "reward"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["reward", "sft"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("grades", type=Path, nargs="+")
    sys.stdout.write(json.dumps(report(**vars(parser.parse_args())), indent=2, allow_nan=False) + "\n")
