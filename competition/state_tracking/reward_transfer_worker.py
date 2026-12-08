"""Collect the two RANK-DIRECTION-1 policies on the frozen, answer-free GYM-TRANSFER-1 prompts.

The Slurm launcher verifies the image and full base snapshot before mounting them read-only.
A fresh output directory claims the run even when preflight or either model process fails.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import gym_transfer_worker as gym

WEIGHTS = {
    "ordinary": "c932956ada56b8846b71e7f40f3faa07af621944fc5a84d9c30497d17e21100e",
    "permuted": "d8483a9da4a4074a5c91d8b32bfa2686c4df4cda9f7a2da891a2d0ee8a4c5612",
}
# Some checkpoints carry a processor. Permit only the same complete set as the earlier MIT run.
PROCESSOR = {
    "chat_template.jinja": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
    "processor_config.json": "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "tokenizer_config.json": "23fb6a0a9dcbad6f2f799cea038ece2bc33d45e941e7a792e1a4e297388c2047",
}
RESERVE = 120


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_host(model: Path) -> None:
    """Check the visible device and model mount after the outer asset verification."""
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True, timeout=30
    ).splitlines()
    if len(devices) != 1 or "H200" not in devices[0] or int(devices[0].split(",")[-1]) < 100_000:
        raise RuntimeError(f"Expected one H200 with at least 100000 MiB free, got {devices}")
    ram = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if ram < 8 * 1024**2 or shutil.disk_usage("/tmp").free < 10 * 1024**3:
        raise RuntimeError("Insufficient host RAM or temporary space")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    shard = "model-00001-of-00001.safetensors"
    if set(index["weight_map"].values()) != {shard} or (model / shard).stat().st_size != 19_526_019_168:
        raise ValueError("Unexpected Inkling base shard")


def verify_adapters(adapters: Path) -> dict:
    observed = {}
    for arm, weights in WEIGHTS.items():
        folder = adapters / arm
        pins = {"adapter_config.json": gym.CONFIG_HASH, "adapter_model.safetensors": weights}
        names = {p.name for p in folder.iterdir()}
        if names.intersection(PROCESSOR):
            pins.update(PROCESSOR)
        if names - {"trainer_state.json"} != set(pins):
            raise ValueError(f"Unexpected or incomplete {arm} adapter file set")
        for name, expected in pins.items():
            if sha256(folder / name) != expected:
                raise ValueError(f"Unexpected digest for {arm}/{name}")
        observed[arm] = pins
    if set(observed["ordinary"]) != set(observed["permuted"]):
        raise ValueError("Both adapters must use the same processor")
    return observed


def command(arm: str, model: Path, adapters: Path, out: Path) -> list[str]:
    if arm not in WEIGHTS:
        raise ValueError("Unregistered arm")
    args = gym.command("release", out)
    args[args.index("--local-model") + 1] = str(model)
    args[args.index("--out") + 1] = str(out / arm / "replies.jsonl")
    return [*args, "--adapter", str(adapters / arm)]


def save_record(out: Path, name: str, record: dict) -> None:
    (out / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def seal(out: Path, name: str, record: dict, started: float) -> None:
    files = [f for f in ("inputs.jsonl", "job.json") if (out / f).is_file()]
    digests = {f: sha256(out / f) for f in files}
    record["replies_sha256"] = {}
    for arm in WEIGHTS:
        relative = f"{arm}/replies.jsonl"
        if (out / relative).is_file():
            digests[relative] = record["replies_sha256"][arm] = sha256(out / relative)
    record["elapsed_seconds"] = time.monotonic() - started
    save_record(out, name, record)
    digests[f"{name}.json"] = sha256(out / f"{name}.json")
    (out / f"{name}.sha256").write_text("".join(f"{digest}  {file}\n" for file, digest in digests.items()))


def measure(model: Path, adapters: Path, inputs: Path, out: Path, revision: str) -> None:
    started = time.monotonic()
    out.mkdir(exist_ok=False, parents=True)
    stage = "preflight"
    record = {
        "revision": revision,
        "base_revision": gym.RELEASE_SNAPSHOT.name,
        "inputs_sha256": gym.REQUEST_SHA,
        "commands": {arm: command(arm, model, adapters, out) for arm in WEIGHTS},
        "hardware": "H200",
        "timeout": gym.TIMEOUT,
    }
    try:
        if not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Full committed revision required")
        data = inputs.read_bytes()
        ids = gym.validate(data, gym.REQUEST_SHA)
        (out / "inputs.jsonl").write_bytes(data)
        record["checkpoint_sha256"] = verify_adapters(adapters)
        save_record(out, "job", record)
        verify_host(model)
        prompt_counts = None
        for arm, args in record["commands"].items():
            stage = arm
            (out / arm).mkdir()
            remaining = gym.TIMEOUT - RESERVE - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("No collection time remaining")
            # Each process loads the original base and exactly one adapter. The writer flushes each reply.
            subprocess.run(args, check=True, timeout=remaining)
            counts = gym.check_replies(out / arm / "replies.jsonl", ids)
            if prompt_counts is not None and counts != prompt_counts:
                raise ValueError("Prompt lengths differ between arms")
            prompt_counts = counts
        stage = "validation"
        if sha256(out / "inputs.jsonl") != gym.REQUEST_SHA:
            raise ValueError("Blind prompts changed during collection")
    except BaseException as exc:
        record["failure"] = {"stage": stage, "type": type(exc).__name__, "message": str(exc)}
        seal(out, "failed", record, started)
        raise
    seal(out, "finished", record, started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("model", "adapters", "inputs", "out"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    measure(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
