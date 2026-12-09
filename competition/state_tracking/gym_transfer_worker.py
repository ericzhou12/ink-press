"""Blind two-model collection for the registered GYM-TRANSFER-1 roster.

No grading code or Reasoning Gym dependency. The collector receives only the frozen prompts.
"""

import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Both platforms mount this same read-only release and trained adapter at these paths.
ROOT = Path("/mnt/halo")
RELEASE_SNAPSHOT = (
    ROOT / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
)
CONFIG_HASH = "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0"
ADAPTERS = {
    "grpo": ("e-grpo-1/checkpoint-71", "452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee"),
}
LABEL = "gym-transfer-1"
COUNT = 120
TIMEOUT = 29000
REQUEST_SHA = "993a4fecfb4c37402c41406dc389ddb68f84821e6f0ba8860c30ae1920cc4d48"
INPUT = f"competition/state_tracking/results/{LABEL}/inputs.jsonl"
PROJECT = ROOT / "state_tracking"


def verify_host() -> None:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    name, free = gpu.split(",")
    ram = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if "H200" not in name or int(free) < 100_000 or ram < 8 * 1024**2 or shutil.disk_usage("/tmp").free < 10 * 1024**3:
        raise RuntimeError(f"Insufficient resources, GPU {gpu}, available RAM {ram} KiB")
    index = json.loads((RELEASE_SNAPSHOT / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if not (RELEASE_SNAPSHOT / shard).stat().st_size:
            raise ValueError(f"Empty model shard {shard}")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def validate(data: bytes, expected: str | None) -> list[str]:
    if not expected or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Missing registration or mismatched blind input")
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in data.splitlines()]
    if len(rows) != COUNT:
        raise ValueError("Expected the complete regular roster")
    ids, prompts = [], set()
    for row in rows:
        if set(row) != {"item_id", "messages"} or not isinstance(row["item_id"], str) or not row["item_id"].strip():
            raise ValueError("Only an item identifier and messages are allowed")
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) != 2:
            raise ValueError("Expected one system and one user message")
        for msg, role in zip(messages, ("system", "user"), strict=True):
            if set(msg) != {"role", "content"} or msg["role"] != role or not isinstance(msg["content"], str):
                raise ValueError("Unexpected message structure")
        question = messages[1]["content"]
        if messages[0]["content"] != "You are a helpful assistant." or not question.endswith(
            "\n\nReply with only the final answer."
        ):
            raise ValueError("Prompt format changed")
        prompts.add(question)
        ids.append(row["item_id"])
    if len(set(ids)) != COUNT or len(prompts) != COUNT:
        raise ValueError("Repeated item ID or question")
    return ids


def command(arm: str, out: Path) -> list[str]:
    args = ["python", "-u", "-m", "competition.role_conflict.replies", "--local-model", str(RELEASE_SNAPSHOT)]
    args += ["--items", str(out / "inputs.jsonl"), "--out", str(out / arm / "replies.jsonl")]
    args += ["--seeds", "0", "--temperature", "0.7", "--max-tokens", "1536", "--concurrency", "1"]
    args += ["--retries", "1", "--extra-body", '{"reasoning_effort":"minimal"}']
    if arm == "grpo":
        args += ["--adapter", str(PROJECT / "checkpoints" / ADAPTERS["grpo"][0])]
    elif arm != "release":
        raise ValueError("Unregistered arm")
    return args


def check_replies(path: Path, ids: list[str], *, cap: int = 1536) -> list[int]:
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in path.read_bytes().splitlines()]
    if [r["item_id"] for r in rows] != ids:
        raise ValueError("Incomplete or mismatched collection")
    for row in rows:
        if type(row["seed"]) is not int or row["seed"] != 0 or row["error"] is not None:
            raise ValueError("Changed seed or failed request")
        for field in ("response", "reasoning"):
            if field not in row or (row[field] is not None and not isinstance(row[field], str)):
                raise ValueError(f"Missing or invalid {field}")
        attempts = row.get("attempts")
        if attempts is not None and (type(attempts) is not int or attempts != 1):
            raise ValueError("Unexpected retry")
        if type(row["prompt_tokens"]) is not int or row["prompt_tokens"] < 1:
            raise ValueError("Invalid prompt count")
        count, finish = row["completion_tokens"], row["finish_reason"]
        if type(count) is not int or not 0 < count <= cap or finish not in ("stop", "length"):
            raise ValueError("Invalid completion metadata")
        if finish == "length" and count != cap:
            raise ValueError("Unexpected cutoff")
        if type(row["seconds"]) not in (float, int) or not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
            raise ValueError("Invalid time")
    return [row["prompt_tokens"] for row in rows]


def local_commit():
    """Each reply is already flushed to the mounted filesystem by the writer."""


def run_arm(args, path, started, commit=local_commit, *, timeout=TIMEOUT, label=LABEL, count=COUNT):
    if time.monotonic() - started >= timeout - 120:
        raise TimeoutError("No collection time remaining")
    with subprocess.Popen(args, cwd="/workspace") as process:
        try:
            while process.poll() is None:
                remaining = timeout - 120 - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Saving incomplete raw replies before deadline")
                try:
                    process.wait(timeout=min(60, remaining))
                except subprocess.TimeoutExpired:
                    n = path.read_bytes().count(b"\n") if path.exists() else 0
                    sys.stdout.write(f"{label} {path.parent.name} {n}/{count}\n")
                    sys.stdout.flush()
                    commit()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)


def job_record(revision: str):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Full committed revision required")
    out = PROJECT / "evals" / LABEL
    commands = {arm: command(arm, out) for arm in ("release", "grpo")}
    _, weights = ADAPTERS["grpo"]
    files = {"adapter_model.safetensors": weights, "adapter_config.json": CONFIG_HASH}
    return {
        "revision": revision,
        "inputs_sha256": REQUEST_SHA,
        "commands": commands,
        "hardware": "H200",
        "timeout": TIMEOUT,
        "checkpoint_sha256": files,
    }


def measure(revision: str, data: bytes, started: float, commit=local_commit):
    ids = validate(data, REQUEST_SHA)
    record = job_record(revision)
    out = PROJECT / "evals" / LABEL
    out.mkdir(exist_ok=False, parents=True)
    (out / "inputs.jsonl").write_bytes(data)
    (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    commit()
    try:
        verify_host()
        folder = ADAPTERS["grpo"][0]
        for name, expected in record["checkpoint_sha256"].items():
            if hashlib.sha256((PROJECT / "checkpoints" / folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected adapter file {name}")
        prompt_counts = None
        record["replies_sha256"] = {}
        for arm, args in record["commands"].items():
            (out / arm).mkdir()
            path = out / arm / "replies.jsonl"
            run_arm(args, path, started, commit)
            counts = check_replies(path, ids)
            if prompt_counts is not None and counts != prompt_counts:
                raise ValueError("Prompt lengths differ between arms")
            prompt_counts = counts
            record["replies_sha256"][arm] = hashlib.sha256(path.read_bytes()).hexdigest()
            commit()
        record["elapsed_seconds"] = time.monotonic() - started
        (out / "finished.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        commit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    measure(args.revision, (Path("/workspace") / INPUT).read_bytes(), started)


if __name__ == "__main__":
    main()
