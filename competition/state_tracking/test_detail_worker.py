"""Exercise the MIT collection path with synthetic replies and no model or grader."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from . import detail_worker as worker


def test_blind_roster_and_sampling():
    data = worker.INPUT.read_bytes()
    assert len(worker.validate(data)) == 44
    with pytest.raises(ValueError, match="digest"):
        worker.validate(data + b" ")
    for arm in ("release", "grpo"):
        args = worker.command(arm, Path("/out"))
        assert args[:4] == ["python", "-u", "-m", "competition.role_conflict.replies"]
        params = dict(zip(args[4::2], args[5::2], strict=True))
        if arm == "grpo":
            assert params.pop("--adapter") == "/mnt/halo/state_tracking/checkpoints/e-grpo-1/checkpoint-71"
        assert params == {
            "--items": "/out/inputs.jsonl",
            "--out": f"/out/{arm}/replies.jsonl",
            "--local-model": str(worker.gym.RELEASE_SNAPSHOT),
            "--seeds": "0",
            "--temperature": "0.7",
            "--max-tokens": "1536",
            "--concurrency": "1",
            "--retries": "1",
        }


@pytest.mark.parametrize("problem", [None, "timeout", "short", "order", "lengths", "error"])
def test_collection_preserves_the_first_attempt(tmp_path, monkeypatch, problem):
    out = tmp_path / "run"
    calls = []

    def run(args, *, timeout, check):
        assert timeout == 7200 and check
        path = Path(args[args.index("--out") + 1])
        arm = path.parent.name
        calls.append(arm)
        rows = [
            {
                "item_id": key,
                "seed": 0,
                "error": None,
                "prompt_tokens": 15,
                "completion_tokens": 10,
                "seconds": 1,
                "finish_reason": "stop",
                "response": "fixture",
                "reasoning": None,
            }
            for key in worker.validate((out / "inputs.jsonl").read_bytes())
        ]
        if arm == "grpo":
            if problem == "short":
                rows.pop()
            if problem == "order":
                rows.reverse()
            if problem == "lengths":
                rows[0]["prompt_tokens"] += 1
            if problem == "error":
                rows[0]["error"] = "failed"
        if problem == "timeout":
            rows = rows[:1]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if problem == "timeout":
            raise subprocess.TimeoutExpired(args, timeout)

    monkeypatch.setattr(worker.gym, "verify_host", lambda: None)
    monkeypatch.setattr(worker.subprocess, "run", run)
    if problem:
        with pytest.raises(subprocess.TimeoutExpired if problem == "timeout" else ValueError):
            worker.collect("a" * 40, out)
        assert not (out / "finished.json").exists()
    else:
        worker.collect("a" * 40, out)
    assert calls == (["release"] if problem == "timeout" else ["release", "grpo"])
    status = "incomplete" if problem else "finished"
    lines = (out / f"{status}.sha256").read_text().splitlines()
    assert len(lines) == len(calls) + 3
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        worker.collect("a" * 40, out)
