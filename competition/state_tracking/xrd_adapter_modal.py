"""Collect the pinned adapter on the original 16 XRD canary prompts."""

import time
from pathlib import Path

from . import gym_transfer_worker as gym
from . import panel_worker as worker
from .panel_modal import configure

PANEL = worker.XRD_ADAPTER_PILOT
app, volume, register = configure(PANEL, "xrd_adapter")


@register
def collect(revision: str) -> None:
    started = time.monotonic()
    volume.reload()
    data = (Path("/workspace") / PANEL.filename).read_bytes()
    ids = worker.requests(PANEL, data)
    record = worker.job(PANEL, revision)
    args = record["commands"].pop("grpo")
    record["commands"] = {"grpo": args}
    out = gym.PROJECT / "evals" / PANEL.label
    out.mkdir(parents=True, exist_ok=False)
    (out / "inputs.jsonl").write_bytes(data)
    worker.save_record(out, "job", record)
    volume.commit()
    path = out / "grpo" / "replies.jsonl"
    try:
        gym.verify_host()
        checkpoint = gym.PROJECT / "checkpoints" / gym.ADAPTERS["grpo"][0]
        for name, digest in worker.WEIGHTS.items():
            if worker.sha256(checkpoint / name) != digest:
                raise ValueError(f"Changed adapter file {name}")
        path.parent.mkdir()
        gym.run_arm(args, path, started, volume.commit, timeout=PANEL.timeout, label=PANEL.label, count=PANEL.count)
        gym.check_replies(path, ids, cap=PANEL.cap)
        elapsed = time.monotonic() - started
        worker.save_record(out, "finished", record | {"elapsed_seconds": elapsed, "replies_sha256": worker.sha256(path)})
    except BaseException as exc:
        worker.save_record(out, "failed", {"error": type(exc).__name__, "elapsed_seconds": time.monotonic() - started})
        raise
    finally:
        volume.commit()
