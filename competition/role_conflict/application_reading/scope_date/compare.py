"""Compare saved release and E1 replies on the frozen MIT site/date roster."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from ...paired_precision import read_jsonl
from ..pilot import score

DATA = Path(__file__).parent
INPUT_SHA256 = "2e7bea65a8a1f6907d24ebdad8b06eee9d606307180d9820f98394694d6fca80"
ADAPTER = "balanced-masked-e1/checkpoint-125"
FILES = {
    "cases.jsonl": "22eb28a9b60f039ffcf886f13114fd27ccd57b17dd0cada1bd712977c3e24cd9",
    "key.jsonl": "f31e62ca7b785a55436cca5ef3985b25aebff26bd8710c7514f13c4f55b306d1",
}
CHANGE = {
    "sd01": "site",
    "sd02": "site",
    "sd03": "site",
    "sd04": "site",
    "sd05": "date",
    "sd06": "date",
    "sd07": "date",
    "sd08": "date",
}
OUTCOMES = ("preserved", "gained", "lost", "both_wrong", "unavailable")


def load_run(directory, adapter):
    diagnostics = json.loads((directory / "diagnostics.json").read_text())
    expected = {
        "input_sha256": INPUT_SHA256,
        "seed": 0,
        "temperature": 0,
        "max_new_tokens": 96,
        "reasoning_effort": "none",
        "adapter": adapter,
        "items": 16,
    }
    for field, value in expected.items():
        if field not in diagnostics or diagnostics[field] != value:
            raise ValueError(f"Unexpected {field} in {directory}")
    replies = list(read_jsonl(directory / "raw.jsonl"))
    if adapter is not None and replies:
        parity = diagnostics.get("prompt_parity") or {}
        if parity.get("matched_prompts") != 16 or not re.fullmatch(
            r"[0-9a-f]{64}", parity.get("token_ids_sha256", "")
        ):
            raise ValueError("E1 replies require verified prompt-token parity")
        if diagnostics.get("receipts") != len(replies):
            raise ValueError("E1 receipt count differs from the saved replies")
    return score(replies, cases_path=DATA / "cases.jsonl", key_path=DATA / "key.jsonl")


def transition(release, candidate):
    if release is None or candidate is None:
        return "unavailable"
    return {
        (True, True): "preserved",
        (False, True): "gained",
        (True, False): "lost",
        (False, False): "both_wrong",
    }[release, candidate]


def count(rows):
    counts = Counter(dict.fromkeys(OUTCOMES, 0))
    counts.update(row["transition"] for row in rows)
    return dict(counts)


def compare(release_path, candidate_path):
    for name, digest in FILES.items():
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} differs from the frozen evaluation")
    release = load_run(release_path, None)
    candidate = load_run(candidate_path, ADAPTER)
    questions = {}
    for item, before in release["by_item"].items():
        after = candidate["by_item"][item]
        questions[item] = {
            "release": before,
            "candidate": after,
            "transition": transition(before["grounded"], after["grounded"]),
        }
    pairs = {}
    for case_id, before in release["by_case"].items():
        left = before["grounded_2_of_2"]
        right = candidate["by_case"][case_id]["grounded_2_of_2"]
        pairs[case_id] = {
            "change": CHANGE[case_id],
            "capacity": "equal" if before["relation"] == "agreement" else "different",
            "release": left,
            "candidate": right,
            "transition": transition(left, right),
        }
    return {
        "question_transitions": count(questions.values()),
        "pair_transitions": count(pairs.values()),
        "pairs_by_change": {
            change: count(pair for pair in pairs.values() if pair["change"] == change) for change in ("site", "date")
        },
        "pairs_by_capacity": {
            capacity: count(pair for pair in pairs.values() if pair["capacity"] == capacity)
            for capacity in ("equal", "different")
        },
        "questions": questions,
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(compare(args.release, args.candidate), indent=2) + "\n")


if __name__ == "__main__":
    main()
