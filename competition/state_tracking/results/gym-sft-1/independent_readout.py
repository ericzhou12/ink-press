"""Read out GYM-SFT-1 from the sealed supervised replies and the archived replies of the submitted adapter, by
the rule of design.md: generated tokens, the adapter less the supervised one, on the 100 primary questions.

Run from the repository root: PYTHONPATH=. python -B competition/state_tracking/results/gym-sft-1/independent_readout.py
"""

import hashlib
import json
import sys
from pathlib import Path

from competition.state_tracking.gym_pairs import arm, compare
from competition.state_tracking.readout import load

ROOT = Path(__file__).resolve().parent
EARLIER = ROOT.parent / "gym-transfer-1"
SHA256 = {
    ROOT / "raw/sft/replies.jsonl": "73bd6955f0e5615d61ec323c245dc5dea6b2ae5d08a2fe8c5116ac87c6a975ec",
    EARLIER / "raw/grpo/replies.jsonl": "2715c22c42f4382d30836d022d262086e8320b66c2dac9f8d6698bf18349fb78",
    EARLIER / "roster.jsonl": "767a6658ff571212264efbcf605031e46ae5ba20131208dbc9782f8b47de03df",
    EARLIER / "grades_grpo.jsonl": "3c47e0b4ec0749943891d4b9645b00ccd6b04472f28021a515f9376378c5b542",
}


def main() -> None:
    for path, digest in SHA256.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} is not the sealed file")
    task = {item["item_id"]: item["task"] for item in load(EARLIER / "roster.jsonl")}
    grpo = arm(EARLIER / "grades_grpo.jsonl", EARLIER / "raw/grpo/replies.jsonl")
    sft = arm(ROOT / "grades_sft.jsonl", ROOT / "raw/sft/replies.jsonl")
    report = {
        "run": "GYM-SFT-1",
        "rule": "generated tokens, e-grpo-1 less e-sft-2, 100 primary questions; pass needs the interval's upper "
        "end below zero and at most two fewer right for e-grpo-1",
        **compare(task, grpo, sft, ("grpo", "sft")),
    }
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    (ROOT / "readout.json").write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
