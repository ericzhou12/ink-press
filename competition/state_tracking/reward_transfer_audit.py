"""Verify the complete REWARD-TRANSFER-1 raw archive before independent grading, without any answer key."""

import argparse
import json
import sys
from pathlib import Path

from . import gym_transfer_worker as gym
from . import reward_transfer_worker as worker
from .gym_transfer_audit import read_object

REVISION = "2549af4322d0121e6322c66e78d6a7877dca62ee"
ADAPTERS = Path("/research/adapters")
OUTPUT = Path("/research/output/reward-transfer-1")
ARMS = ("ordinary", "permuted")
FILES = ("inputs.jsonl", "job.json", "ordinary/replies.jsonl", "permuted/replies.jsonl", "finished.json")


def expected_job() -> dict:
    """Reconstruct the exact MIT launch, including the processor files present on both adapters."""
    return {
        "revision": REVISION,
        "base_revision": gym.RELEASE_SNAPSHOT.name,
        "inputs_sha256": gym.REQUEST_SHA,
        "commands": {arm: worker.command(arm, gym.RELEASE_SNAPSHOT, ADAPTERS, OUTPUT) for arm in ARMS},
        "hardware": "H200",
        "timeout": gym.TIMEOUT,
        "checkpoint_sha256": {
            arm: {
                "adapter_config.json": gym.CONFIG_HASH,
                "adapter_model.safetensors": worker.WEIGHTS[arm],
                **worker.PROCESSOR,
            }
            for arm in ARMS
        },
    }


def audit(folder: Path) -> dict:
    """Check fixed paths only. Never open a filename supplied by the downloaded checksum manifest."""
    if any((folder / f"failed.{suffix}").exists() for suffix in ("json", "sha256")):
        raise ValueError("Failed collection cannot be released for grading")
    for name in (*FILES, "finished.sha256"):
        path = folder / name
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked raw file {name}")
    hashes = {name: worker.sha256(folder / name) for name in FILES}
    lines = (folder / "finished.sha256").read_text(encoding="ascii").splitlines()
    if sorted(lines) != sorted(f"{digest}  {name}" for name, digest in hashes.items()):
        raise ValueError("Missing, duplicate, unexpected or changed terminal checksum")
    ids = gym.validate((folder / "inputs.jsonl").read_bytes(), gym.REQUEST_SHA)
    expected = expected_job()
    job = read_object(folder / "job.json")
    if job != expected or list(job["commands"]) != list(ARMS):
        raise ValueError("Unexpected launch settings, revision or adapter hashes")
    arm_hashes = {arm: hashes[f"{arm}/replies.jsonl"] for arm in ARMS}
    if arm_hashes["ordinary"] == arm_hashes["permuted"]:
        raise ValueError("Identical raw reply files across arms")
    finished = read_object(folder / "finished.json")
    elapsed = finished.pop("elapsed_seconds", None)
    if type(elapsed) not in (int, float) or not 0 < elapsed <= gym.TIMEOUT:
        raise ValueError("Invalid or missing collection duration")
    if finished != expected | {"replies_sha256": arm_hashes} or list(finished["commands"]) != list(ARMS):
        raise ValueError("Completion record or per-arm worker hashes differ")
    ordinary, permuted = (gym.check_replies(folder / arm / "replies.jsonl", ids) for arm in ARMS)
    if ordinary != permuted:
        raise ValueError("Prompt lengths differ between arms")
    return {"revision": REVISION, "pairs": len(ids), "elapsed_seconds": elapsed, "replies_sha256": arm_hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.folder), indent=2, allow_nan=False) + "\n")
