"""Check the ungraded DETAIL-1 download against the prelaunch pins without reading any answers from a key."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import detail_worker as worker
from .gym_transfer_audit import read_object

HERE = worker.INPUT.parent
BUNDLE_SHA = "c8ce630ec7dd9bb7bdf6943c1f681094da338344c87bbadd38dddc453d0dc027"
OUT = Path("/mnt/halo/state_tracking/evals/detail-1")
FILES = ("inputs.jsonl", "job.json", "finished.json", "release/replies.jsonl", "grpo/replies.jsonl")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(folder: Path) -> dict:
    """Only read fixed paths. A checksum list is evidence, never a source of paths to open."""
    bundle = HERE / "mit-bundle.sha256"
    if digest(bundle) != BUNDLE_SHA:
        raise ValueError("Changed prelaunch manifest")
    pins = {name: sha for sha, name in (line.split("  ", 1) for line in bundle.read_text().splitlines())}
    source = HERE / "source.revision"
    if digest(source) != pins["source.revision"]:
        raise ValueError("Changed source revision")
    if folder.is_symlink() or {p.name for p in folder.iterdir()} != {
        "release",
        "grpo",
        "inputs.jsonl",
        "job.json",
        "finished.json",
        "finished.sha256",
    }:
        raise ValueError("Expected only a complete raw archive")
    for name in (*FILES, "finished.sha256"):
        path = folder / name
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked file {name}")
    for arm in worker.ARMS:
        if {p.name for p in (folder / arm).iterdir()} != {"replies.jsonl"}:
            raise ValueError("Unexpected files in arm")
    hashes = {name: digest(folder / name) for name in FILES}
    expected = [f"{sha}  {name}" for name, sha in hashes.items()]
    if (folder / "finished.sha256").read_text().splitlines() != expected:
        raise ValueError("Terminal checksums differ")
    if hashes["inputs.jsonl"] != pins["code/competition/state_tracking/results/detail-1/inputs.jsonl"]:
        raise ValueError("Unexpected input roster")
    ids = worker.validate((folder / "inputs.jsonl").read_bytes())
    job = read_object(folder / "job.json")
    revision = source.read_text().strip()
    expected_job = {
        "revision": revision,
        "inputs_sha256": hashes["inputs.jsonl"],
        "seconds_per_arm": 7200,
        "commands": {arm: worker.command(arm, OUT) for arm in worker.ARMS},
        "checkpoint_sha256": {f: pins[f"adapter/{f}"] for f in ("adapter_config.json", "adapter_model.safetensors")},
    }
    if job != expected_job or tuple(job["commands"]) != worker.ARMS:
        raise ValueError("Unexpected source, generation settings or checkpoint")
    status = read_object(folder / "finished.json")
    elapsed = status.pop("elapsed_seconds", None)
    if status != {"last_stage": "grpo"} or type(elapsed) not in (int, float) or not 0 < elapsed <= 15600:
        raise ValueError("Invalid completion record")
    lengths = [worker.gym.check_replies(folder / arm / "replies.jsonl", ids) for arm in worker.ARMS]
    if lengths[0] != lengths[1]:
        raise ValueError("Prompt lengths differ")
    if hashes["release/replies.jsonl"] == hashes["grpo/replies.jsonl"]:
        raise ValueError("Identical raw files require investigation")
    return {"revision": revision, "pairs": len(ids), "elapsed_seconds": elapsed, "sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.write(json.dumps(audit(parser.parse_args().folder), indent=2) + "\n")
