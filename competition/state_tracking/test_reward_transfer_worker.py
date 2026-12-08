"""Offline checks for the one-shot matched reward comparison. No answer key or GPU is needed."""

import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from . import reward_transfer_worker as worker

RESULTS = Path(__file__).parent / "results"
INPUTS = RESULTS / "gym-transfer-1/inputs.jsonl"


def test_registered_pins_and_commands():
    pins = json.loads((RESULTS / "rank-direction-1/raw/verified-checkpoints.json").read_text())
    assert tuple(worker.WEIGHTS) == ("ordinary", "permuted")
    assert worker.gym.TIMEOUT == 29_000
    assert len(worker.gym.validate(INPUTS.read_bytes(), worker.gym.REQUEST_SHA)) == 120
    bundle = (RESULTS / "gym-transfer-1/mit-bundle.sha256").read_text().splitlines()
    for name, digest in worker.PROCESSOR.items():
        assert f"{digest}  adapter/{name}" in bundle
    for arm, weights in worker.WEIGHTS.items():
        assert weights == pins[arm]["adapter_model.safetensors"]
        assert pins[arm]["adapter_config.json"] == worker.gym.CONFIG_HASH
        cmd = worker.command(arm, Path("/model"), Path("/adapters"), Path("/out"))
        assert cmd[:4] == ["python", "-u", "-m", "competition.role_conflict.replies"]
        assert dict(zip(cmd[4::2], cmd[5::2], strict=True)) == {
            "--local-model": "/model",
            "--adapter": f"/adapters/{arm}",
            "--items": "/out/inputs.jsonl",
            "--out": f"/out/{arm}/replies.jsonl",
            "--seeds": "0",
            "--temperature": "0.7",
            "--max-tokens": "1536",
            "--concurrency": "1",
            "--retries": "1",
            "--extra-body": '{"reasoning_effort":"minimal"}',
        }
    with pytest.raises(ValueError, match="Unregistered"):
        worker.command("reversed", Path("/model"), Path("/adapters"), Path("/out"))


@pytest.fixture
def job(tmp_path, monkeypatch):
    adapters = tmp_path / "adapters"
    weights = {}
    for arm in worker.WEIGHTS:
        folder = adapters / arm
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(arm.encode())
        (folder / "adapter_config.json").write_bytes(b"config")
        weights[arm] = hashlib.sha256(arm.encode()).hexdigest()
    monkeypatch.setattr(worker, "WEIGHTS", weights)
    monkeypatch.setattr(worker.gym, "CONFIG_HASH", hashlib.sha256(b"config").hexdigest())
    monkeypatch.setattr(worker, "verify_host", Mock())
    monkeypatch.setattr(worker.subprocess, "run", Mock(side_effect=AssertionError("Unexpected inference")))
    return {
        "model": tmp_path / "model",
        "adapters": adapters,
        "inputs": INPUTS,
        "out": tmp_path / "output",
        "revision": "a" * 40,
    }


def check_seal(out, name):
    record = json.loads((out / f"{name}.json").read_text())
    manifest = (out / f"{name}.sha256").read_text().splitlines()
    assert {line.split("  ")[1] for line in manifest} == {
        str(p.relative_to(out)) for p in out.rglob("*") if p.is_file() and p.suffix != ".sha256"
    }
    for line in manifest:
        digest, rel = line.split("  ")
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == digest
    assert record["replies_sha256"] == {path.parent.name: worker.sha256(path) for path in out.glob("*/replies.jsonl")}
    return record


@pytest.mark.parametrize("bad", ["revision", "input", "swapped", "processor", "extra"])
def test_preflight_fails_before_inference(job, bad):
    folder = job["adapters"] / "permuted"
    if bad == "revision":
        job["revision"] = "abc"
    elif bad == "input":
        path = job["out"].parent / "changed.jsonl"
        path.write_bytes(INPUTS.read_bytes() + b"\n")
        job["inputs"] = path
    elif bad == "swapped":
        (folder / "adapter_model.safetensors").write_bytes(b"ordinary")
    elif bad == "processor":
        (folder / "tokenizer.json").write_bytes(b"wrong")
    else:
        (folder / "config.json").write_bytes(b"override")
    with pytest.raises(ValueError):
        worker.measure(**job)
    assert check_seal(job["out"], "failed")["failure"]["stage"] == "preflight"
    worker.subprocess.run.assert_not_called()


@pytest.mark.parametrize("error", [None, "timeout", "mismatch", "incomplete", "retry", "expired"])
def test_two_fresh_processes_share_budget_and_preserve_partial_evidence(job, monkeypatch, error):
    clock = [0]
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    calls = []

    def collect(cmd, *, check, timeout):
        assert check and timeout == 29_000 - 120 - clock[0]
        path = Path(cmd[cmd.index("--out") + 1])
        arm = path.parent.name
        calls.append(arm)
        clock[0] += 29_000 if error == "expired" else 600
        rows = [
            {
                "item_id": json.loads(line)["item_id"],
                "seed": 0,
                "error": None,
                "response": arm,
                "reasoning": None,
                "attempts": 1,
                "prompt_tokens": 40,
                "completion_tokens": 2,
                "finish_reason": "stop",
                "seconds": 0.2,
            }
            for line in INPUTS.read_text().splitlines()
        ]
        if arm == "permuted":
            if error == "mismatch":
                rows[-1]["prompt_tokens"] += 1
            if error == "retry":
                rows[0]["attempts"] = 2
            if error in {"incomplete", "timeout"}:
                rows.pop()
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        if arm == "permuted" and error == "timeout":
            raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(worker.subprocess, "run", collect)
    out = job["out"]
    if error:
        kind = {"timeout": subprocess.TimeoutExpired, "expired": TimeoutError}.get(error, ValueError)
        with pytest.raises(kind):
            worker.measure(**job)
        assert check_seal(out, "failed")["failure"]["stage"] == "permuted"
        assert not (out / "finished.json").exists()
    else:
        worker.measure(**job)
        record = check_seal(out, "finished")
        assert record["elapsed_seconds"] == 1200
        assert len(set(record["replies_sha256"].values())) == 2
        assert (out / "inputs.jsonl").read_bytes() == INPUTS.read_bytes()
    with pytest.raises(FileExistsError):
        worker.measure(**job)
    assert calls == (["ordinary"] if error == "expired" else ["ordinary", "permuted"])


@pytest.mark.parametrize("gpus", ["NVIDIA A100, 123456", "H200, 99999", "H200, 123456\nH200, 120000"])
def test_require_one_h200(tmp_path, monkeypatch, gpus):
    monkeypatch.setattr(worker.subprocess, "check_output", Mock(return_value=gpus))
    with pytest.raises(RuntimeError, match="one H200"):
        worker.verify_host(tmp_path)
