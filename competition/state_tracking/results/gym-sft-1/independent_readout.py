"""Read out GYM-SFT-1 from the sealed supervised replies and the archived replies of the submitted adapter, by
the rule of design.md: generated tokens, the adapter less the supervised one, on the 100 primary questions.

Run from the repository root: PYTHONPATH=. python -B competition/state_tracking/results/gym-sft-1/independent_readout.py
"""

import hashlib
import json
import sys
from pathlib import Path
from random import Random
from statistics import mean

from competition.state_tracking.readout import load

ROOT = Path(__file__).resolve().parent
EARLIER = ROOT.parent / "gym-transfer-1"
CONTROLS = ("course_schedule", "rotten_oranges")  # one constant answer is often right: read apart
HEAVY = ("binary_alternation", "string_splitting")  # the two tasks that held most of the earlier saving
SHA256 = {
    ROOT / "raw/sft/replies.jsonl": "73bd6955f0e5615d61ec323c245dc5dea6b2ae5d08a2fe8c5116ac87c6a975ec",
    EARLIER / "raw/grpo/replies.jsonl": "2715c22c42f4382d30836d022d262086e8320b66c2dac9f8d6698bf18349fb78",
    EARLIER / "roster.jsonl": "767a6658ff571212264efbcf605031e46ae5ba20131208dbc9782f8b47de03df",
    EARLIER / "grades_grpo.jsonl": "3c47e0b4ec0749943891d4b9645b00ccd6b04472f28021a515f9376378c5b542",
}


def interval(changes: list[float]) -> list[float]:
    """The design's interval: 2,000 means of the paired differences redrawn with replacement by Random(0), the
    sorted means at zero-based indices 50 and 1949."""
    rng = Random(0)
    means = sorted(mean(rng.choices(changes, k=len(changes))) for _ in range(2000))
    return [means[50], means[1949]]


def arm(grades: Path, replies: Path) -> dict[str, dict]:
    right = {row["item_id"]: row["right"] for row in load(grades)}
    return {
        row["item_id"]: {
            "right": right[row["item_id"]],
            "tokens": row["completion_tokens"],
            "cut_off": row["finish_reason"] == "length",
        }
        for row in load(replies)
    }


def describe(ids: list[str], grpo: dict, sft: dict) -> dict:
    changes = [grpo[i]["tokens"] - sft[i]["tokens"] for i in ids]
    both = [grpo[i]["tokens"] - sft[i]["tokens"] for i in ids if grpo[i]["right"] and sft[i]["right"]]
    only_grpo = [i for i in ids if grpo[i]["right"] and not sft[i]["right"]]
    only_sft = [i for i in ids if sft[i]["right"] and not grpo[i]["right"]]
    return {
        "questions": len(ids),
        "grpo_right": sum(grpo[i]["right"] for i in ids),
        "sft_right": sum(sft[i]["right"] for i in ids),
        "grpo_cut_off": sum(grpo[i]["cut_off"] for i in ids),
        "sft_cut_off": sum(sft[i]["cut_off"] for i in ids),
        "grpo_tokens": mean(grpo[i]["tokens"] for i in ids),
        "sft_tokens": mean(sft[i]["tokens"] for i in ids),
        "token_difference": mean(changes),
        "token_difference_interval": interval(changes),
        "only_grpo_right": len(only_grpo),
        "only_grpo_right_where_sft_was_cut_off": sum(sft[i]["cut_off"] for i in only_grpo),
        "only_sft_right": len(only_sft),
        "only_sft_right_where_grpo_was_cut_off": sum(grpo[i]["cut_off"] for i in only_sft),
        "both_right": len(both),
        "token_difference_both_right": mean(both) if both else None,
        "grpo_shorter_on": sum(change < 0 for change in changes),
    }


def main() -> None:
    for path, digest in SHA256.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} is not the sealed file")
    task = {item["item_id"]: item["task"] for item in load(EARLIER / "roster.jsonl")}
    grpo = arm(EARLIER / "grades_grpo.jsonl", EARLIER / "raw/grpo/replies.jsonl")
    sft = arm(ROOT / "grades_sft.jsonl", ROOT / "raw/sft/replies.jsonl")
    if (
        set(grpo) != set(task)
        or set(sft) != set(task)
        or None in [g["right"] for g in (*grpo.values(), *sft.values())]
    ):
        raise ValueError("An arm does not hold one graded reply for each of the 120 questions")
    ids = sorted(task)
    primary_ids = [i for i in ids if task[i] not in CONTROLS]
    primary = describe(primary_ids, grpo, sft)
    primary["accuracy_guard_met"] = primary["grpo_right"] >= primary["sft_right"] - 2
    primary["passed"] = primary["token_difference_interval"][1] < 0 and primary["accuracy_guard_met"]
    report = {
        "run": "GYM-SFT-1",
        "rule": "generated tokens, e-grpo-1 less e-sft-2, 100 primary questions; pass needs the interval's upper "
        "end below zero and at most two fewer right for e-grpo-1",
        "primary_100": primary,
        "without_the_two_heavy_tasks": describe([i for i in primary_ids if task[i] not in HEAVY], grpo, sft),
        "controls_20": describe([i for i in ids if task[i] in CONTROLS], grpo, sft),
        "by_task": {
            name: describe([i for i in ids if task[i] == name], grpo, sft) for name in sorted(set(task.values()))
        },
    }
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    (ROOT / "readout.json").write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
