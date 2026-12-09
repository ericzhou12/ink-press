"""Read out GYM-SEED-3 by the rule of design.md: five arms side by side on the 100 primary Reasoning Gym
questions and on the 20 controls, and each GRPO training seed against the supervised adapter.

Run from the repository root, after grading the new arm with gym_tasks:
  PYTHONPATH=. python -B competition/state_tracking/results/gym-seed-3/independent_readout.py GRADES REPLIES
"""

import hashlib
import json
import sys
from pathlib import Path

from competition.state_tracking.gym_pairs import CONTROLS, arm, describe, side_by_side
from competition.state_tracking.readout import load

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
FIRST = RESULTS / "gym-transfer-1"
ARCHIVED = {
    "release": (FIRST / "grades_release.jsonl", FIRST / "raw/release/replies.jsonl"),
    "seed0": (FIRST / "grades_grpo.jsonl", FIRST / "raw/grpo/replies.jsonl"),
    "seed2": (
        RESULTS / "reward-transfer-1/grades_ordinary.jsonl",
        RESULTS / "reward-transfer-1/raw/ordinary/replies.jsonl",
    ),
    "supervised": (RESULTS / "gym-sft-1/grades_sft.jsonl", RESULTS / "gym-sft-1/raw/sft/replies.jsonl"),
}
SEEDS = ("seed0", "seed2", "seed3")
SHA256 = {
    FIRST / "roster.jsonl": "767a6658ff571212264efbcf605031e46ae5ba20131208dbc9782f8b47de03df",
    FIRST / "grades_release.jsonl": "c23b7b3f03db8f8d5fec9f5fa330ef87efdb8e98a6b90fb6e70070e3a9ea58fd",
    FIRST / "raw/release/replies.jsonl": "7fdfcd61f7dbe46f324955714d6d21a881fa184cfaeb8da1860ee872eb00714d",
    FIRST / "grades_grpo.jsonl": "3c47e0b4ec0749943891d4b9645b00ccd6b04472f28021a515f9376378c5b542",
    FIRST / "raw/grpo/replies.jsonl": "2715c22c42f4382d30836d022d262086e8320b66c2dac9f8d6698bf18349fb78",
    RESULTS
    / "reward-transfer-1/grades_ordinary.jsonl": "570f149aebfa8da1b43824a4c595971fa74944295689c99779145e5c662cd0ee",
    RESULTS
    / "reward-transfer-1/raw/ordinary/replies.jsonl": "e9422caf2e61ab7e27c6ad9bef523dc7629d5dcef9636194f133c99da5ba5126",
    RESULTS / "gym-sft-1/grades_sft.jsonl": "9f3e4bf46103a1d285f8ce75e287eed279a2cbd275826db3f6a0ef9fce1bd05b",
    RESULTS / "gym-sft-1/raw/sft/replies.jsonl": "73bd6955f0e5615d61ec323c245dc5dea6b2ae5d08a2fe8c5116ac87c6a975ec",
}


def main() -> None:
    grades, replies = Path(sys.argv[1]), Path(sys.argv[2])
    for path, digest in SHA256.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} is not the sealed file")
    task = {item["item_id"]: item["task"] for item in load(FIRST / "roster.jsonl")}
    arms = {name: arm(*paths) for name, paths in ARCHIVED.items()} | {"seed3": arm(grades, replies)}
    for name, scores in arms.items():
        if set(scores) != set(task) or None in [score["right"] for score in scores.values()]:
            raise ValueError(f"the {name} arm does not hold one graded reply for each question")
    ids = sorted(task)
    groups = {
        "primary_100": [i for i in ids if task[i] not in CONTROLS],
        "controls_20": [i for i in ids if task[i] in CONTROLS],
    }
    report = {"run": "GYM-SEED-3", "seed3_replies_sha256": hashlib.sha256(replies.read_bytes()).hexdigest()}
    for label, chosen in groups.items():
        right = [sum(arms[name][i]["right"] for i in chosen) for name in SEEDS]
        report[label] = {
            **side_by_side(chosen, arms),
            "grpo_seeds_right_range": [min(right), max(right)],
            "against_supervised": {
                name: describe(chosen, arms[name], arms["supervised"], (name, "supervised")) for name in SEEDS
            },
            "against_release": {
                name: describe(chosen, arms[name], arms["release"], (name, "release")) for name in SEEDS
            },
        }
    report["primary_right_by_task"] = {
        name: {arm_name: sum(arms[arm_name][i]["right"] for i in ids if task[i] == name) for arm_name in arms}
        for name in sorted(set(task.values()) - set(CONTROLS))
    }
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    (ROOT / "independent_readout.json").write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
