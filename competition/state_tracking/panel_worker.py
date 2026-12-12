"""Collect fixed panels without access to the generator, answers or grader."""

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import gym_transfer_worker as gym
from .reward_transfer_worker import PROCESSOR, save_record, sha256


@dataclass(frozen=True)
class Panel:
    label: str
    digest: str
    count: int
    cap: int
    timeout: int
    arm_seconds: tuple[int, int] | None = None

    @property
    def filename(self):
        return f"competition/state_tracking/results/{self.label}/inputs.jsonl"


XRD = Panel("xrd-transfer-1", "80c971226365effa6e273e5c3a482f9c74c85e2805b6c56ef8dedf390e4e5abe", 96, 768, 18500)
XRD_ADAPTER_PILOT = Panel(
    "xrd-adapter-pilot", "c608bc6dcb49039f675580a09cd97c4b495091de8b85d9276520658ba4695020", 16, 768, 3600
)
TWO_SOURCES = Panel(
    "two-sources-1", "05ac800ffddf7b78f0f0fb88a0b255424a4dba32317b910aa6c9f166c9793be2", 80, 768, 14400
)
IFEVAL = Panel(
    "ifeval-1", "f8bee169305ec547caad8d0a53a8845090a09d1aca369f6b6055e6be90b8de30", 80, 2048, 24600, (13500, 11000)
)
QUERY_SWITCH = tuple(
    Panel(f"query-switch-1-{index}", digest, 12, 768, 2480)
    for index, digest in enumerate(
        (
            "03c7000e6eb488dbaad2eb8a9e070f3ab0d21154260ab4c0a2833bcb240247f1",
            "87ef0476c87867cd47661a4a1b45353f210c3e2bc48c09f95e9dbcc1ad9b9d3e",
            "65d06a0956d553ecc018e846b7e5c3255c9ea407ba5a5f97d208bfcd9ad915e8",
            "234ff65a52e798f09fa11daef660e54d280294cb3b3815c40efb9743f183aa63",
            "5b754e1cf24cdfbfed634f57d0c8dd97b67552619d72d58c646e85bd3cc3dad5",
            "e9fc0a6088bc05ff388ea71ccf040b8869e5aaec00155662d259b968ceeb60c8",
        )
    )
)
LATEST_START = datetime(2026, 12, 9, 9, tzinfo=UTC).timestamp()
ARMS = ("release", "grpo")
WEIGHTS = {"adapter_model.safetensors": gym.ADAPTERS["grpo"][1], "adapter_config.json": gym.CONFIG_HASH, **PROCESSOR}
FILES = ("inputs.jsonl", "job.json", "release/replies.jsonl", "grpo/replies.jsonl", "finished.json")


def requests(panel: Panel, data: bytes) -> list[str]:
    if hashlib.sha256(data).hexdigest() != panel.digest:
        raise ValueError("Unregistered prompts")
    if panel not in (XRD, XRD_ADAPTER_PILOT, IFEVAL, TWO_SOURCES, *QUERY_SWITCH):
        raise ValueError("Unrecognized panel")
    rows = [json.loads(line, object_pairs_hook=gym.unique_object) for line in data.splitlines()]
    ids = []
    for row in rows:
        if set(row) != {"item_id", "messages"} or len(row["messages"]) != 2:
            raise ValueError("Unexpected request fields")
        system, user = row["messages"]
        if system != {"role": "system", "content": "You are a helpful assistant."} or set(user) != {"role", "content"}:
            raise ValueError("Invalid messages")
        if user["role"] != "user" or not isinstance(user["content"], str) or not user["content"].strip():
            raise ValueError("Invalid user message")
        if panel == IFEVAL and not re.fullmatch(r"ifeval-[0-9]+", row["item_id"]):
            raise ValueError("Invalid IFEval ID")
        if panel != IFEVAL and row["item_id"] != hashlib.sha256(user["content"].encode()).hexdigest()[:24]:
            raise ValueError("Prompt ID mismatch")
        ids.append(row["item_id"])
    if len(ids) != panel.count or len(set(ids)) != panel.count or (panel != IFEVAL and ids != sorted(ids)):
        raise ValueError("Incomplete or unordered roster")
    return ids


def job(panel: Panel, revision: str) -> dict:
    if not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Full source revision required")
    out = gym.PROJECT / "evals" / panel.label
    commands = {arm: gym.command(arm, out) for arm in ARMS}
    for args in commands.values():
        args[args.index("--max-tokens") + 1] = str(panel.cap)
    return {
        "label": panel.label,
        "revision": revision,
        "base_revision": gym.RELEASE_SNAPSHOT.name,
        "inputs_sha256": panel.digest,
        "checkpoint_sha256": WEIGHTS,
        "commands": commands,
        "hardware": "H200",
        "timeout": panel.timeout,
        "arm_seconds": list(panel.arm_seconds) if panel.arm_seconds else None,
    }


def receipt(out: Path, files) -> str:
    return "".join(f"{sha256(out / name)}  {name}\n" for name in files)


def measure(panel: Panel, revision: str, data: bytes, started: float, commit) -> None:
    latest = min(LATEST_START, datetime(2026, 12, 9, 15, 30, tzinfo=UTC).timestamp() - panel.timeout)
    if panel in QUERY_SWITCH:
        latest = datetime(2026, 12, 12, 18, tzinfo=UTC).timestamp() - panel.timeout
    if time.time() > latest:
        raise TimeoutError("Study launch window closed")
    ids = requests(panel, data)
    record = job(panel, revision)
    out = gym.PROJECT / "evals" / panel.label
    # Commit the exclusive claim before loading either model. A preemption cannot restart collection.
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs.jsonl").write_bytes(data)
    save_record(out, "job", record)
    commit()
    try:
        gym.verify_host()
        checkpoint = gym.PROJECT / "checkpoints" / gym.ADAPTERS["grpo"][0]
        lengths = None
        for index, (arm, args) in enumerate(record["commands"].items()):
            if {p.name for p in checkpoint.iterdir()} != set(WEIGHTS):
                raise ValueError("Unexpected checkpoint inventory")
            for name, digest in WEIGHTS.items():
                if sha256(checkpoint / name) != digest:
                    raise ValueError(f"Changed adapter file {name}")
            if sha256(out / "inputs.jsonl") != panel.digest:
                raise ValueError("Changed input")
            path = out / arm / "replies.jsonl"
            path.parent.mkdir()
            clock, limit = started, panel.timeout
            if panel.arm_seconds:
                clock = time.monotonic()
                limit = min(panel.arm_seconds[index], panel.timeout - (clock - started))
            gym.run_arm(args, path, clock, commit, timeout=limit, label=panel.label, count=panel.count)
            counts = gym.check_replies(path, ids, cap=panel.cap)
            if lengths is not None and counts != lengths:
                raise ValueError("Prompt lengths differ")
            lengths = counts
            commit()
        seconds = time.monotonic() - started
        if not 0 < seconds <= panel.timeout or sha256(out / "inputs.jsonl") != panel.digest:
            raise ValueError("Invalid timing or input")
        save_record(out, "finished", record | {"elapsed_seconds": seconds})
        (out / "finished.sha256").write_text(receipt(out, FILES))
    except BaseException as exc:
        save_record(out, "failed", {"error": type(exc).__name__, "elapsed_seconds": time.monotonic() - started})
        files = [name for name in (*FILES, "failed.json") if (out / name).is_file()]
        (out / "failed.sha256").write_text(receipt(out, files))
        raise
    finally:
        commit()


def audit(panel: Panel, out: Path, revision: str) -> dict:
    """Check a retrieved archive without reading any answers from a key or scoring model replies."""
    if any((out / name).exists() for name in ("failed.json", "failed.sha256")):
        raise ValueError("Failed collection")
    if any((out / name).is_symlink() for name in (*FILES, *ARMS, "finished.sha256")):
        raise ValueError("Symlink in archive")
    if (out / "finished.sha256").read_text() != receipt(out, FILES):
        raise ValueError("Archive checksum mismatch")
    ids = requests(panel, (out / "inputs.jsonl").read_bytes())
    plan = job(panel, revision)
    done = json.loads((out / "finished.json").read_bytes(), object_pairs_hook=gym.unique_object)
    elapsed = done.pop("elapsed_seconds", None)
    if type(elapsed) not in (int, float) or not 0 < elapsed <= panel.timeout:
        raise ValueError("Invalid collection duration")
    if plan != done or plan != json.loads((out / "job.json").read_bytes(), object_pairs_hook=gym.unique_object):
        raise ValueError("Run differs from registration")
    a, b = (gym.check_replies(out / arm / "replies.jsonl", ids, cap=panel.cap) for arm in ARMS)
    if a != b:
        raise ValueError("Different prompt lengths")
    return {"pairs": len(ids), "elapsed_seconds": elapsed, "revision": revision, "inputs_sha256": panel.digest}
