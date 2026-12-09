"""Explore what a service can detect from the finish reason alone, without regrading.

Run python -BS -m competition.state_tracking.cutoff_replay. Each model has exactly one
sealed answer per question. A second answer is never conditioned on the first.
"""

import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path

from .gym_paired_recount import GRPO_GRADES_SHA, side
from .gym_transfer_worker import REQUEST_SHA, validate
from .reward_transfer_sensitivity import PRIMARY, SEPARATE, read

ROOT = Path(__file__).parent / "results"
PINS = {
    "release": (
        "7fdfcd61f7dbe46f324955714d6d21a881fa184cfaeb8da1860ee872eb00714d",
        "c23b7b3f03db8f8d5fec9f5fa330ef87efdb8e98a6b90fb6e70070e3a9ea58fd",
    ),
    "sft": (
        "73bd6955f0e5615d61ec323c245dc5dea6b2ae5d08a2fe8c5116ac87c6a975ec",
        "9f3e4bf46103a1d285f8ce75e287eed279a2cbd275826db3f6a0ef9fce1bd05b",
    ),
    "grpo": (
        "2715c22c42f4382d30836d022d262086e8320b66c2dac9f8d6698bf18349fb78",
        GRPO_GRADES_SHA,
    ),
}


def load():
    arms = {}
    for arm, pins in PINS.items():
        folder = ROOT / ("gym-sft-1" if arm == "sft" else "gym-transfer-1")
        ids = validate((folder / "raw/inputs.jsonl").read_bytes(), REQUEST_SHA)
        files = (folder / "raw" / arm / "replies.jsonl", folder / f"grades_{arm}.jsonl")
        if tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in files) != pins:
            raise ValueError("Sealed replies or labels changed")
        arms[arm] = side(ids, *map(read, files))
    return arms


def replay(first, backup, tasks):
    """Look only at the initial stop reason to decide. Always pay for every selected generation."""
    if backup is not None and (first.keys() != backup.keys() or any(first[k].task != backup[k].task for k in first)):
        raise ValueError("Unpaired questions")
    n = calls = extra = correct = stopped_wrong = cuts = tokens = 0
    for uid, initial in first.items():
        if initial.task not in tasks:
            continue
        n += 1
        tokens += initial.tokens
        final = initial
        if backup is not None and initial.cutoff:
            calls += 1
            final = backup[uid]
            extra += final.tokens
        correct += final.right
        cuts += final.cutoff
        stopped_wrong += not final.right and not final.cutoff
    return {
        "questions": n,
        "correct": correct,
        "wrong_normal_stop": stopped_wrong,
        "final_cutoffs": cuts,
        "extra_calls": calls,
        "extra_tokens": extra,
        "total_generated": tokens + extra,
    }


def table(arms, tasks):
    return {
        a if b is None else f"{a}_then_{b}": replay(first, arms.get(b), tasks)
        for a, first in arms.items()
        for b in [None, *arms]
        if a != b
    }


def report():
    arms = load()
    result = {"primary": table(arms, PRIMARY), "controls": table(arms, SEPARATE)}
    for count in (1, 2):
        rows = []
        for omitted in combinations(sorted(PRIMARY), count):
            t = table(arms, PRIMARY.difference(omitted))
            rows.append(
                {
                    "omitted": list(omitted),
                    "release_extra_right": t["release_then_sft"]["correct"] - t["release"]["correct"],
                    "grpo_extra_right": t["grpo_then_sft"]["correct"] - t["grpo"]["correct"],
                    "release_then_sft_minus_sft_right": t["release_then_sft"]["correct"] - t["sft"]["correct"],
                    "sft_minus_grpo_right": t["sft"]["correct"] - t["grpo"]["correct"],
                    "sft_minus_grpo_tokens": t["sft"]["total_generated"] - t["grpo"]["total_generated"],
                }
            )
        result[f"omit_{count}"] = rows
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2, allow_nan=False) + "\n")
