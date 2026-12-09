"""No GPU or real generated text is used in the job simulations."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import gym_seed_worker as worker
from . import gym_transfer_worker as gym
from . import panel_receipt

REV = "a" * 40
HERE = Path(__file__).parent / "results"
REQUESTS = HERE / "gym-transfer-1/inputs.jsonl"


def test_pins_and_generation_settings():
    checkpoint = json.loads((HERE / "seed-stability-1/raw/replication/checkpoint.json").read_text())
    for key in ("adapter_config.json", "adapter_model.safetensors"):
        assert checkpoint[key] == worker.WEIGHTS[key]
    old = json.loads((HERE / "reward-transfer-1/raw/job.json").read_text())["commands"]["ordinary"]
    new = worker.record(REV)["commands"]["seed3"]
    for flag in ("--items", "--out", "--adapter"):
        new[new.index(flag) + 1] = old[old.index(flag) + 1]
    assert old == new
    with pytest.raises(ValueError, match="revision"):
        worker.record("short")


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    source = HERE / "gym-transfer-1/raw/grpo/replies.jsonl"
    ids = gym.validate(REQUESTS.read_bytes(), gym.REQUEST_SHA)
    lengths = gym.check_replies(source, ids)
    rows = [
        {
            "item_id": item_id,
            "seed": 0,
            "prompt_tokens": n,
            "completion_tokens": 2,
            "response": "dummy",
            "reasoning": None,
            "error": None,
            "malformed": None,
            "finish_reason": "stop",
            "attempts": None,
            "seconds": 0.01,
        }
        for item_id, n in zip(ids, lengths, strict=True)
    ]
    root, adapter = tmp_path / "new", tmp_path / "adapter"
    adapter.mkdir()
    for key in worker.WEIGHTS:
        (adapter / key).write_bytes(key.encode())
        monkeypatch.setitem(worker.WEIGHTS, key, hashlib.sha256(key.encode()).hexdigest())
    clock = iter(range(10, 1000, 5))
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(worker, "OUTPUT", root)
    monkeypatch.setattr(worker, "ADAPTER", adapter)
    monkeypatch.setattr(gym, "INPUT", REQUESTS)
    monkeypatch.setattr(gym, "verify_host", lambda: None)

    def simulate(args, path, started, *, timeout, label):
        assert label == "gym-seed-3" and timeout == 11900 and started == 10
        assert args == worker.record(REV)["commands"]["seed3"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    monkeypatch.setattr(gym, "run_arm", simulate)
    return rows, root


def test_success_and_replay_refusal(simulation):
    _, root = simulation
    worker.measure(REV)
    assert worker.audit(root, REV)["replies"] == 120
    with pytest.raises(FileExistsError):
        worker.measure(REV)
    with pytest.raises(ValueError, match="metadata"):
        worker.audit(root, "b" * 40)
    path = root / worker.REPLIES
    path.write_text(path.read_text().replace("dummy", "tampered"))
    with pytest.raises(ValueError, match="checksum"):
        worker.audit(root, REV)


@pytest.mark.parametrize("mutation", ["prompt", "partial", "retry", "error", "tools", "weights", "extra_file"])
def test_incomplete_or_invalid_never_seals(simulation, mutation):
    rows, root = simulation
    if mutation == "prompt":
        rows[0]["prompt_tokens"] += 1
    elif mutation == "partial":
        rows.pop()
    elif mutation == "retry":
        rows[0]["attempts"] = 2
    elif mutation == "error":
        rows[0]["error"] = "failure"
    elif mutation == "tools":
        rows[0]["tool_calls"] = ["unused"]
    elif mutation == "weights":
        (worker.ADAPTER / "adapter_model.safetensors").write_bytes(b"bad")
    else:
        (worker.ADAPTER / "extra").touch()
    with pytest.raises(ValueError):
        worker.measure(REV)
    assert (root / "failed.json").is_file()
    assert not (root / "finished.sha256").exists()
    with pytest.raises(ValueError, match="inventory"):
        worker.audit(root, REV)


def test_seed3_final_answers_only(simulation, tmp_path):
    rows, root = simulation
    rows[0]["reasoning"] = "private scratch data"
    rows[1]["response"] = "fictional@example.org"
    worker.measure(REV)
    dest = tmp_path / "review"
    report = panel_receipt.seal_seed3(root, REV, grader=dest)
    assert report == panel_receipt.seal_seed3(root, REV, verify=dest)
    assert report["review_flags"] == [{"file": "seed3.jsonl", "line": 2, "category": "email address"}]
    assert "fictional" not in json.dumps(report)
    blob = (dest / "seed3.jsonl").read_text()
    assert "private scratch data" not in blob and len(blob.splitlines()) == 120
    assert json.loads(blob.splitlines()[1])["response"] == rows[1]["response"]


def test_seed3_reject_impossible_timing(simulation, tmp_path):
    rows, root = simulation
    rows[0]["seconds"] = 6
    worker.measure(REV)
    dest = tmp_path / "review"
    with pytest.raises(ValueError, match="timing"):
        panel_receipt.seal_seed3(root, REV, grader=dest)
    assert not dest.exists()
