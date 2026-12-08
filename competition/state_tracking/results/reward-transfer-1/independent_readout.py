"""Read out REWARD-TRANSFER-1 from the sealed replies of the two seed-2 adapters, by the rule of design.md:
generated tokens, the short-first reward less the permuted one, on the 100 primary questions.

Run from the repository root: PYTHONPATH=. python -B competition/state_tracking/results/reward-transfer-1/independent_readout.py
"""

import hashlib
import json
import sys
from pathlib import Path

from competition.state_tracking.gym_pairs import CONTROLS, arm, compare
from competition.state_tracking.readout import load

ROOT = Path(__file__).resolve().parent
ROSTER = ROOT.parent / "gym-transfer-1" / "roster.jsonl"
EARLY = 768  # the design's earlier threshold, in generated tokens
SHA256 = {
    ROOT / "raw/ordinary/replies.jsonl": "e9422caf2e61ab7e27c6ad9bef523dc7629d5dcef9636194f133c99da5ba5126",
    ROOT / "raw/permuted/replies.jsonl": "d52f68e7e19d2491b9b769be89496aa41c4b98f6a9c01294311a6d616df4a5a9",
    ROSTER: "767a6658ff571212264efbcf605031e46ae5ba20131208dbc9782f8b47de03df",
}


def main() -> None:
    for path, digest in SHA256.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} is not the sealed file")
    task = {item["item_id"]: item["task"] for item in load(ROSTER)}
    arms = {
        name: arm(ROOT / f"grades_{name}.jsonl", ROOT / f"raw/{name}/replies.jsonl")
        for name in ("ordinary", "permuted")
    }
    report = {
        "run": "REWARD-TRANSFER-1",
        "rule": "generated tokens, the short-first reward less the permuted one, 100 primary questions; pass "
        "needs the interval's upper end below zero and at most two fewer right for the short-first reward",
        **compare(task, arms["ordinary"], arms["permuted"], ("ordinary", "permuted")),
    }
    report["primary_100"][f"right_within_{EARLY}_tokens"] = {
        name: sum(
            reply["right"] and reply["tokens"] <= EARLY for i, reply in replies.items() if task[i] not in CONTROLS
        )
        for name, replies in arms.items()
    }
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    (ROOT / "readout.json").write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
