"""One blind MIT inference arm. Audit locally with --audit DIR --revision SHA."""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from . import gym_transfer_worker as gym
from .reward_transfer_worker import PROCESSOR, save_record, sha256

LABEL = "gym-seed-3"
TIMEOUT = 11900
WEIGHTS = {
    "adapter_model.safetensors": "5c2fd8d50aeda0baf14471571d81a77f3efd71d890013043598bf5e1ddf97308",
    "adapter_config.json": gym.CONFIG_HASH,
    **PROCESSOR,
}
PROMPTS = "4f45b563008e3c1a807c0ea238dcd9a7a2551c3d5bf69ee235285cf95dc1c80d"
ADAPTER = Path("/research/adapter")
OUTPUT = Path("/research/output/gym-seed-3")
REPLIES = "seed3/replies.jsonl"
FILES = ("inputs.jsonl", "job.json", REPLIES, "finished.json")


def record(revision):
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Full source revision required")
    args = gym.command("release", OUTPUT)
    args[args.index("--out") + 1] = str(OUTPUT / REPLIES)
    args += ["--adapter", str(ADAPTER)]
    return {
        "label": LABEL,
        "revision": revision,
        "hardware": "H200",
        "checkpoint_sha256": WEIGHTS,
        "training_seed": 3,
        "step": 71,
        "inputs_sha256": gym.REQUEST_SHA,
        "prompt_lengths_sha256": PROMPTS,
        "commands": {"seed3": args},
        "timeout": TIMEOUT,
    }


def check(path, ids):
    lengths = gym.check_replies(path, ids)
    blob = "".join(f"{i} {n}\n" for i, n in zip(ids, lengths, strict=True))
    if hashlib.sha256(blob.encode()).hexdigest() != PROMPTS:
        raise ValueError("Prompt lengths differ from prior arms")
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        # The native local backend emits null for attempts. gym.check_replies rejects retries.
        if "attempts" not in row or row.get("tool_calls"):
            raise ValueError("Unexpected attempt or tool use")


def receipt(root):
    return "".join(f"{sha256(root / name)}  {name}\n" for name in FILES)


def measure(revision):
    started = time.monotonic()
    plan = record(revision)
    data = Path(gym.INPUT).read_bytes()
    ids = gym.validate(data, gym.REQUEST_SHA)
    OUTPUT.mkdir(exist_ok=False)
    save_record(OUTPUT, "job", plan)
    (OUTPUT / "inputs.jsonl").write_bytes(data)
    try:
        gym.verify_host()
        if {p.name for p in ADAPTER.iterdir()} != set(WEIGHTS):
            raise ValueError("Unexpected checkpoint inventory")
        for name, pin in WEIGHTS.items():
            if (ADAPTER / name).is_symlink() or sha256(ADAPTER / name) != pin:
                raise ValueError("Changed checkpoint")
        path = OUTPUT / REPLIES
        path.parent.mkdir()
        gym.run_arm(plan["commands"]["seed3"], path, started, timeout=TIMEOUT, label=LABEL)
        check(path, ids)
        if sha256(OUTPUT / "inputs.jsonl") != gym.REQUEST_SHA:
            raise ValueError("Changed inputs")
        save_record(OUTPUT, "finished", plan | {"elapsed_seconds": time.monotonic() - started})
        (OUTPUT / "finished.sha256").write_text(receipt(OUTPUT))
    except BaseException as exc:
        save_record(OUTPUT, "failed", {"error": type(exc).__name__, "elapsed_seconds": time.monotonic() - started})
        raise


def audit(root, revision):
    expected = record(revision)
    paths = {*FILES, "finished.sha256", "seed3"}
    if root.is_symlink() or {str(p.relative_to(root)) for p in root.rglob("*")} != paths:
        raise ValueError("Unexpected or incomplete inventory")
    if any((root / name).is_symlink() for name in paths):
        raise ValueError("Unexpected archive link")
    original = receipt(root)
    if (root / "finished.sha256").read_text() != original:
        raise ValueError("Archive checksum mismatch")
    for name in ("job", "finished"):
        row = json.loads((root / f"{name}.json").read_bytes(), object_pairs_hook=gym.unique_object)
        if name == "finished":
            elapsed = row.pop("elapsed_seconds", None)
            if type(elapsed) not in (int, float) or not 0 < elapsed <= TIMEOUT:
                raise ValueError("Invalid elapsed time")
        if expected != row:
            raise ValueError("Unexpected job metadata")
    ids = gym.validate((root / "inputs.jsonl").read_bytes(), gym.REQUEST_SHA)
    check(root / REPLIES, ids)
    if receipt(root) != original:
        raise ValueError("Archive changed during audit")
    return {"revision": revision, "replies": len(ids), "elapsed_seconds": elapsed, "sha256": original.splitlines()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--audit", type=Path)
    mode.add_argument("--collect", action="store_true")
    opts = parser.parse_args()
    if opts.collect:
        measure(opts.revision)
    else:
        sys.stdout.write(json.dumps(audit(opts.audit, opts.revision), indent=2) + "\n")
