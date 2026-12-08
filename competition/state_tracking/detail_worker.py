"""Collect the frozen DETAIL-1 requests on one MIT H200. No roster or grading code is needed."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

from . import gym_transfer_worker as gym

REQUEST_SHA = "d72918585c56d6ee1eb071268b52bec47c35a6a5ecdfb2e176157f5a633f89d3"
INPUT = Path(__file__).parent / "results/detail-1/inputs.jsonl"
ARM_SECONDS = 7200
ARMS = ("release", "grpo")


def command(arm: str, out: Path) -> list[str]:
    """The earlier collector sets minimal effort. DETAIL-1 must leave effort unset."""
    args = gym.command(arm, out)
    i = args.index("--extra-body")
    return args[:i] + args[i + 2 :]


def validate(data: bytes) -> list[str]:
    if hashlib.sha256(data).hexdigest() != REQUEST_SHA:
        raise ValueError("Unexpected DETAIL-1 input digest")
    rows = [json.loads(line, object_pairs_hook=gym.unique_object) for line in data.splitlines()]
    ids = [row["item_id"] for row in rows]
    if len(ids) != 44 or len(set(ids)) != 44 or any(set(row) != {"item_id", "messages"} for row in rows):
        raise ValueError("Expected 44 distinct answer-free requests")
    return ids


def checkpoint_hashes(args: list[str]) -> dict[str, str]:
    """Read the files at the exact mount the adapter process will use."""
    folder = Path(args[args.index("--adapter") + 1])
    observed = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (folder / name).open("rb") as source:
            observed[name] = hashlib.file_digest(source, "sha256").hexdigest()
    return observed


def collect(revision: str, out: Path) -> None:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Full committed revision required")
    data = INPUT.read_bytes()
    ids = validate(data)
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs.jsonl").write_bytes(data)
    record = {
        "revision": revision,
        "inputs_sha256": REQUEST_SHA,
        "seconds_per_arm": ARM_SECONDS,
        "commands": {arm: command(arm, out) for arm in ARMS},
    }
    status = "incomplete"
    stage = "preflight"
    try:
        record["checkpoint_sha256"] = checkpoint_hashes(record["commands"]["grpo"])
        (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
        if record["checkpoint_sha256"] != {
            "adapter_config.json": gym.CONFIG_HASH,
            "adapter_model.safetensors": gym.ADAPTERS["grpo"][1],
        }:
            raise ValueError("Unexpected mounted checkpoint")
        gym.verify_host()
        prompts = None
        for arm, args in record["commands"].items():
            stage = arm
            if arm == "grpo" and checkpoint_hashes(args) != record["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed after the release arm")
            path = out / arm / "replies.jsonl"
            path.parent.mkdir()
            subprocess.run(args, check=True, timeout=ARM_SECONDS)
            counts = gym.check_replies(path, ids)
            if prompts is not None and prompts != counts:
                raise ValueError("Prompt lengths differ between arms")
            prompts = counts
        status = "finished"
    finally:
        report = {"last_stage": stage, "elapsed_seconds": time.monotonic() - started}
        (out / f"{status}.json").write_text(json.dumps(report, indent=2) + "\n")
        files = ["inputs.jsonl", "job.json", f"{status}.json", *(f"{arm}/replies.jsonl" for arm in ARMS)]
        lines = [f"{hashlib.sha256((out / f).read_bytes()).hexdigest()}  {f}\n" for f in files if (out / f).is_file()]
        (out / f"{status}.sha256").write_text("".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    collect(parser.parse_args().revision, gym.PROJECT / "evals/detail-1")
