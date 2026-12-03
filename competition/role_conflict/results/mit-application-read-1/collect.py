"""Collect visible answers to the frozen 20-question local Inkling reading pilot."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from datetime import UTC, datetime
from importlib import import_module, metadata
from pathlib import Path

INPUT_SHA256 = "c9a146404887700cf766cf6955824c39e4066bbc0f2d832c31b003bbbc75d727"
SEED = 0
TOKEN_CAP = 96


class RunInterrupted(Exception):
    """The scheduler or operator signaled a running collection."""


def utc_now():
    return datetime.now(UTC).isoformat()


def interrupt_run(signum, frame):
    raise RunInterrupted(signal.Signals(signum).name)


def load_inputs(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT_SHA256:
        raise ValueError("Unexpected input bytes for the frozen roster.")
    return [json.loads(line) for line in data.splitlines()]


def save_status(path, values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def gpu_info():
    args = ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    return subprocess.check_output(args, text=True, timeout=10).strip().splitlines()


def collect(items, respond, raw, status, status_path):
    for item in items:
        status["active_item"] = item["item_id"]
        save_status(status_path, status)
        row = {"item_id": item["item_id"], "seed": SEED, "error": None, "response": None, "finish_reason": None}
        failure = None
        try:
            reply = respond(item, SEED)
            for field in ("response", "finish_reason", "prompt_tokens", "completion_tokens", "seconds"):
                row[field] = reply.get(field)
            if reply.get("error") is not None:
                raise RuntimeError("generation failed")
            if row["finish_reason"] not in ("stop", "length"):
                raise ValueError("missing or unexpected finish reason")
            if reply.get("malformed") or reply.get("tool_calls") or not isinstance(row["response"], str):
                row["malformed"] = "unparseable turn, unexpected call, or missing visible text"
                row["response"] = None
                if row["finish_reason"] == "stop":
                    failure = ValueError("unusable generated turn")
        except Exception as exc:
            failure = exc
            row["error"] = str(exc) if isinstance(exc, RunInterrupted) else type(exc).__name__
        raw.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        raw.flush()
        os.fsync(raw.fileno())
        status["receipts"] += 1
        if failure is not None:
            raise failure
    status["active_item"] = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local snapshot directory")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Directory for raw.jsonl and diagnostics.json")
    args = parser.parse_args()
    items = load_inputs(args.inputs)
    if not (args.model / "config.json").is_file():
        parser.error("the model path must be a local snapshot")
    os.environ["HF_HUB_OFFLINE"] = "1"
    args.out.mkdir(exist_ok=True, parents=True)
    raw_path = args.out / "raw.jsonl"
    status_path = args.out / "diagnostics.json"
    if status_path.exists():
        parser.error("diagnostics.json already exists")
    started = time.monotonic()
    status = {
        "status": "loading",
        "started_utc": utc_now(),
        "receipts": 0,
        "items": len(items),
        "active_item": None,
        "input_sha256": INPUT_SHA256,
        "seed": SEED,
        "temperature": 0,
        "max_new_tokens": TOKEN_CAP,
        "reasoning_effort": "none",
        "adapter": None,
        "software": {},
    }
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupt_run)
    with raw_path.open("x", encoding="utf-8") as raw:
        try:
            save_status(status_path, status)
            status["gpu_name_driver_memory_mib"] = gpu_info()
            status["software"] = {pkg: metadata.version(pkg) for pkg in ("torch", "transformers")}
            loader = import_module("competition.role_conflict.local_model")
            respond = loader.build_local_responder(
                str(args.model), None, temperature=0, max_tokens=TOKEN_CAP, extra={"reasoning_effort": "none"}
            )
            status["status"] = "collecting"
            collect(items, respond, raw, status, status_path)
            status["status"] = "complete"
        except Exception as exc:
            status["status"] = "interrupted" if isinstance(exc, RunInterrupted) else "failed"
            status["failure_type"] = type(exc).__name__
            raise
        finally:
            status.update(finished_utc=utc_now(), elapsed_seconds=time.monotonic() - started)
            save_status(status_path, status)


if __name__ == "__main__":
    main()
