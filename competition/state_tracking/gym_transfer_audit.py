"""Verify the downloaded GYM-TRANSFER-1 records against the worker before releasing the key."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import gym_transfer_worker as worker

FILES = ("inputs.jsonl", "job.json", "finished.json", "release/replies.jsonl", "grpo/replies.jsonl")


def read_object(path):
    return json.loads(path.read_bytes(), object_pairs_hook=worker.unique_object)


def audit(root, revision):
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in FILES}
    if hashes != read_object(root / "sha256.json"):
        raise ValueError("Changed or missing archive digest")
    ids = worker.validate((root / "inputs.jsonl").read_bytes(), worker.REQUEST_SHA)
    expected = worker.job_record(revision)
    if read_object(root / "job.json") != expected:
        raise ValueError("Unexpected launch settings")
    finished = read_object(root / "finished.json")
    elapsed = finished.pop("elapsed_seconds", None)
    if type(elapsed) not in (int, float) or not 0 < elapsed <= worker.TIMEOUT:
        raise ValueError("Incomplete run or invalid duration")
    arm_hashes = {arm: hashes[f"{arm}/replies.jsonl"] for arm in expected["commands"]}
    if finished != expected | {"replies_sha256": arm_hashes}:
        raise ValueError("Completion record or worker reply hashes differ")
    counts = [worker.check_replies(root / arm / "replies.jsonl", ids) for arm in arm_hashes]
    if counts[0] != counts[1]:
        raise ValueError("Prompt lengths differ between arms")
    return {"revision": revision, "pairs": len(ids), "elapsed_seconds": elapsed, "replies_sha256": arm_hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.root, args.revision), indent=2, allow_nan=False) + "\n")
