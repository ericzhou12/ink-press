"""Collect GYM-SFT-1 without solutions. The CLI only checks a downloaded archive against the original GRPO run."""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from . import gym_transfer_worker as gym
from .reward_transfer_worker import PROCESSOR, save_record, sha256

LABEL = "gym-sft-1"
TIMEOUT = 12_600
RESERVE = 120
ADAPTER = "e-sft-2/checkpoint-72"
PINS = {
    "adapter_model.safetensors": "0290ba7a71564ea1aa896efe51dec4cf966f6b44ec10e8cd1b0151c712329db5",
    "adapter_config.json": gym.CONFIG_HASH,
    **PROCESSOR,
}
GRPO_RAW = Path(__file__).parent / "results/gym-transfer-1/raw"
GRPO_SHA = "2715c22c42f4382d30836d022d262086e8320b66c2dac9f8d6698bf18349fb78"
REPLIES = "sft/replies.jsonl"
FILES = ("inputs.jsonl", "job.json", REPLIES, "finished.json")


def job_record(revision: str) -> dict:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Full committed revision required")
    out = gym.PROJECT / "evals" / LABEL
    args = gym.command("release", out)
    args[args.index("--out") + 1] = str(out / REPLIES)
    args += ["--adapter", str(gym.PROJECT / "checkpoints" / ADAPTER)]
    return {
        "label": LABEL,
        "revision": revision,
        "inputs_sha256": gym.REQUEST_SHA,
        "commands": {"sft": args},
        "hardware": "H200",
        "timeout": TIMEOUT,
        "checkpoint_sha256": PINS,
    }


def run_arm(args, path, started, commit):
    """Use the shorter one-arm deadline and save progress to the volume every minute."""
    deadline = started + TIMEOUT - RESERVE
    if time.monotonic() >= deadline:
        raise TimeoutError("No collection time remaining")
    with subprocess.Popen(args, cwd="/workspace") as process:
        try:
            while process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Saving incomplete replies before deadline")
                try:
                    process.wait(timeout=min(60, remaining))
                except subprocess.TimeoutExpired:
                    n = path.read_bytes().count(b"\n") if path.exists() else 0
                    sys.stdout.write(f"{LABEL} {n}/{gym.COUNT}\n")
                    sys.stdout.flush()
                    commit()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)


def checksums(out: Path, files) -> str:
    return "".join(f"{sha256(out / name)}  {name}\n" for name in files)


def measure(revision: str, data: bytes, started: float, commit=gym.local_commit) -> None:
    ids = gym.validate(data, gym.REQUEST_SHA)
    record = job_record(revision)
    out = gym.PROJECT / "evals" / LABEL
    out.mkdir(exist_ok=False, parents=True)
    (out / "inputs.jsonl").write_bytes(data)
    save_record(out, "job", record)
    commit()
    try:
        folder = gym.PROJECT / "checkpoints" / ADAPTER
        for name, pin in PINS.items():
            if sha256(folder / name) != pin:
                raise ValueError(f"Unexpected SFT digest for {name}")
        gym.verify_host()
        path = out / REPLIES
        path.parent.mkdir()
        run_arm(record["commands"]["sft"], path, started, commit)
        gym.check_replies(path, ids)
        if sha256(out / "inputs.jsonl") != gym.REQUEST_SHA:
            raise ValueError("Input changed during collection")
        record["replies_sha256"] = {"sft": sha256(path)}
        record["elapsed_seconds"] = time.monotonic() - started
        save_record(out, "finished", record)
        (out / "finished.sha256").write_text(checksums(out, FILES))
    except BaseException as exc:
        save_record(out, "failed", {"error": type(exc).__name__, "elapsed_seconds": time.monotonic() - started})
        files = [name for name in (*FILES, "failed.json") if (out / name).is_file()]
        (out / "failed.sha256").write_text(checksums(out, files))
        raise
    finally:
        commit()


def read_object(path: Path) -> dict:
    return json.loads(path.read_bytes(), object_pairs_hook=gym.unique_object)


def audit(folder: Path, revision: str) -> dict:
    """Compare ordered prompt lengths locally only after the single-arm raw collection is complete."""
    if any((folder / name).exists() for name in ("failed.json", "failed.sha256")):
        raise ValueError("Failed collection")
    if any((folder / name).is_symlink() for name in (*FILES, "sft", "finished.sha256")):
        raise ValueError("Linked files in archive")
    if (folder / "finished.sha256").read_bytes() != checksums(folder, FILES).encode():
        raise ValueError("Terminal checksums differ")
    ids = gym.validate((folder / "inputs.jsonl").read_bytes(), gym.REQUEST_SHA)
    expected = job_record(revision)
    if read_object(folder / "job.json") != expected:
        raise ValueError("Unexpected launch settings")
    finished = read_object(folder / "finished.json")
    elapsed = finished.pop("elapsed_seconds", None)
    if type(elapsed) not in (int, float) or not 0 < elapsed <= TIMEOUT:
        raise ValueError("Invalid collection duration")
    sft_sha = sha256(folder / REPLIES)
    if finished != expected | {"replies_sha256": {"sft": sft_sha}} or sft_sha == GRPO_SHA:
        raise ValueError("Completion record or SFT reply hash differs")
    counts = gym.check_replies(folder / REPLIES, ids)
    reference = GRPO_RAW / "grpo/replies.jsonl"
    if sha256(reference) != GRPO_SHA or read_object(GRPO_RAW / "finished.json")["replies_sha256"]["grpo"] != GRPO_SHA:
        raise ValueError("Original GRPO reply hash differs")
    if gym.check_replies(reference, ids) != counts:
        raise ValueError("SFT and GRPO prompt lengths differ")
    return {
        "revision": revision,
        "pairs": len(ids),
        "elapsed_seconds": elapsed,
        "replies_sha256": {"sft": sft_sha, "grpo": GRPO_SHA},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.folder, args.revision), indent=2, allow_nan=False) + "\n")
