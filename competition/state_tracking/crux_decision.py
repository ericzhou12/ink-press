"""Apply the four CRUX-O-2 criteria to archived replies. No model calls.

Run python -m competition.state_tracking.crux_decision --key DIR/key.jsonl --manifest MANIFEST \
    --release BASE --grpo RL
Reply paths are relative to the manifest, whose sha256 map commits to each file.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .crux_score import CAP, _observations, literal, score
from .readout import interval_over_sets

ROOT = Path(__file__).parent / "results" / "crux-o-2"
COMMITMENT = "6b1685be84a3dde91374f2b1ebcf192b3781a9609943f9c5b3aa1af78f1530f7"
SIZE = 64
ARMS = ("release", "grpo")  # Two-arm amendment a998656b.


def checked(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    return raw


def roster(key: Path) -> list[dict]:
    """Check the separate, committed question and key files without emitting any answers."""
    hashes = json.loads(checked(ROOT / "selection.json", COMMITMENT))["sha256"]
    rows = {}
    for name, path in (
        ("inputs.jsonl", ROOT / "inputs.jsonl"),
        ("selection.jsonl", ROOT / "selection.jsonl"),
        ("key.jsonl", key),
    ):
        rows[name] = [json.loads(line) for line in checked(path, hashes[name]).splitlines()]
    keys = rows["key.jsonl"]
    if len(keys) != SIZE or len({k["item_id"] for k in keys}) != SIZE:
        raise ValueError("Expected exactly 64 distinct CRUX-O-2 questions")
    for request, selection, answer in zip(rows["inputs.jsonl"], rows["selection.jsonl"], keys, strict=True):
        message = json.dumps(request["messages"], sort_keys=True, separators=(",", ":")).encode()
        if not request["item_id"] == selection["item_id"] == answer["item_id"]:
            raise ValueError("Question IDs differ")
        if (
            set(request) != {"item_id", "messages"}
            or hashlib.sha256(message).hexdigest() != selection["request_sha256"]
        ):
            raise ValueError("Unrecognized request")
        literal(answer["expected"])
    return keys


def read_replies(manifest: Path, paths: dict[str, str]) -> dict:
    """Use distinct raw files and require the previously published digests before grading."""
    hashes = json.loads(manifest.read_text())["sha256"]
    parent = manifest.resolve().parent
    files = {arm: (parent / path).resolve() for arm, path in paths.items()}
    if (
        set(files) != set(ARMS)
        or len(set(files.values())) != len(ARMS)
        or any(Path(name).is_absolute() for name in paths.values())
        or any(not p.is_relative_to(parent) for p in files.values())
    ):
        raise ValueError("Expected two distinct relative reply files inside the result folder")
    return {
        arm: [json.loads(line) for line in checked(path, hashes[paths[arm]]).splitlines()]
        for arm, path in files.items()
    }


def decision(pair: dict, units: dict[str, int]) -> dict:
    """Use integers at the two strict numerical boundaries. A zero lower endpoint cannot pass."""
    if pair["both_graded"] != SIZE:
        return {"complete": False, "criteria_met": None}
    if len(units) != SIZE:
        raise ValueError("Missing per-question credit differences")
    base, rl = pair["first"], pair["second"]
    before = round(base["generated_tokens"] * SIZE)
    after = round(rl["generated_tokens"] * SIZE)
    # The archived scorer uses binary floats for credit. Bootstrap the same item deltas
    # in multiples of 1/768 to keep a mathematically zero lower bound exactly zero.
    interval = interval_over_sets({key: [value] for key, value in units.items()})
    exact = [endpoint / CAP for endpoint in interval]
    if any(abs(a - b) > 1e-12 for a, b in zip(exact, pair["credit"]["interval"], strict=True)):
        raise ValueError("Credit interval disagrees with the archived scorer")
    tests = {
        "at_most_two_fewer_correct": rl["correct"] >= base["correct"] - 2,
        "at_least_twenty_percent_fewer_tokens": 5 * after <= 4 * before,
        "positive_credit_lower_bound": exact[0] > 0,
    }
    return {
        "complete": True,
        "correct_difference": rl["correct"] - base["correct"],
        "generated_token_reduction": (before - after) / before,
        "credit_interval": exact,
        **tests,
        "criteria_met": all(tests.values()),
    }


def evaluate(keys: list[dict], replies: dict[str, list[dict]]) -> dict:
    """Apply the amended release comparison only. Partial coverage has no pass or fail."""
    if len(keys) != SIZE or set(replies) != set(ARMS):
        raise ValueError("Expected the 64-question roster and only release and GRPO")
    report = score(keys, replies)
    prompts, units = {}, {}
    for rows in replies.values():
        for row in rows:
            if (attempts := row.get("attempts")) is not None and (type(attempts) is not int or attempts != 1):
                raise ValueError("Unexpected retry count")
            if row.get("error"):
                continue
            uid = row["item_id"]
            if prompts.setdefault(uid, row["prompt_tokens"]) != row["prompt_tokens"]:
                raise ValueError("Different prompt token counts for the same question")
    # Reuse the registered literal grader for both calculations.
    from_keys = {key["item_id"]: literal(key["expected"]) for key in keys}
    for arm, rows in replies.items():
        observed, _ = _observations(from_keys, rows)
        units[arm] = {uid: row["accuracy"] * (CAP - row["generated_tokens"]) for uid, row in observed.items()}
    base, rl = units["release"], units["grpo"]
    differences = {i: rl[i] - base[i] for i in rl.keys() & base.keys()}
    outcome = decision(report["paired"]["grpo_vs_release"], differences)
    return {"registered_checks": {"grpo_vs_release": outcome}, "readout": report}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    for arm in ARMS:
        parser.add_argument(f"--{arm}", required=True)
    args = parser.parse_args()
    files = {arm: getattr(args, arm) for arm in ARMS}
    replies = read_replies(args.manifest, files)
    result = evaluate(roster(args.key), replies)
    result["raw_files"] = files
    result["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
