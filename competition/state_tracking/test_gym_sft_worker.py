"""No Modal connections or model loads. Exercise the launch contract, simulated worker and local comparison."""

import hashlib
import json
import runpy
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from . import gym_sft_worker as worker
from . import gym_transfer_worker as gym

RESULTS = Path(__file__).parent / "results"
INPUT = (RESULTS / "gym-transfer-1/inputs.jsonl").read_bytes()
REVISION = "c" * 40


def test_registered_settings():
    heldout = json.loads((RESULTS / "heldout-1/manifest.json").read_text())["arms"]["e-sft-2"]
    assert heldout["checkpoint"] == worker.ADAPTER
    assert heldout["weights_sha256"] == worker.PINS["adapter_model.safetensors"]
    assert len(worker.PINS) == 6
    assert worker.sha256(worker.GRPO_RAW / "grpo/replies.jsonl") == worker.GRPO_SHA
    job = worker.job_record(REVISION)
    assert job["timeout"] == 12600 and worker.RESERVE == 120
    assert list(job["commands"]) == ["sft"]
    args = job["commands"]["sft"]
    assert args[:4] == ["python", "-u", "-m", "competition.role_conflict.replies"]
    opts = dict(zip(args[4::2], args[5::2], strict=True))
    assert opts == {
        "--items": "/mnt/halo/state_tracking/evals/gym-sft-1/inputs.jsonl",
        "--out": "/mnt/halo/state_tracking/evals/gym-sft-1/sft/replies.jsonl",
        "--local-model": str(gym.RELEASE_SNAPSHOT),
        "--adapter": "/mnt/halo/state_tracking/checkpoints/e-sft-2/checkpoint-72",
        "--seeds": "0",
        "--temperature": "0.7",
        "--max-tokens": "1536",
        "--retries": "1",
        "--concurrency": "1",
        "--extra-body": '{"reasoning_effort":"minimal"}',
    }
    with pytest.raises(ValueError, match="revision"):
        worker.job_record("abc")


def test_modal_mounts_and_limits(monkeypatch):
    modal = MagicMock()
    modal.App.return_value.function.return_value = lambda func: func
    image = modal.Image.from_registry.return_value.entrypoint.return_value.env.return_value
    image.add_local_file.return_value = image
    monkeypatch.setitem(sys.modules, "modal", modal)
    module = runpy.run_module("competition.state_tracking.gym_sft_modal")
    modal.App.assert_called_once_with("rex-halo-gym-sft-1", include_source=False)
    modal.Volume.from_name.assert_called_once_with("halo-runs", create_if_missing=False, version=2)
    options = modal.App.return_value.function.call_args.kwargs
    assert options["gpu"] == "H200" and options["max_containers"] == 1 and options["retries"] == 0
    assert options["timeout"] == 12600 and options["startup_timeout"] == 420
    assert options["cpu"] == (4, 4) and options["memory"] == (16384, 65536)
    assert options["env"]["HF_HUB_OFFLINE"] == "1"
    sources = [call.args[0] for call in image.add_local_file.call_args_list]
    assert all((RESULTS.parents[2] / source).is_file() for source in sources)
    assert [name for name in sources if "/results/" in name] == [gym.INPUT]
    assert all(name.endswith(".py") or name == gym.INPUT for name in sources)
    measure = Mock()
    monkeypatch.setattr(module["worker"], "measure", measure)
    monkeypatch.setattr(Path, "read_bytes", lambda self: INPUT)
    module["collect"](REVISION)
    modal.Volume.from_name.return_value.reload.assert_called_once()
    assert measure.call_args.args[:2] == (REVISION, INPUT)
    assert measure.call_args.kwargs["commit"] == modal.Volume.from_name.return_value.commit


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(gym, "PROJECT", tmp_path)
    monkeypatch.setattr(gym, "verify_host", Mock())
    adapter = tmp_path / "checkpoints" / worker.ADAPTER
    adapter.mkdir(parents=True)
    for name in worker.PINS:
        (adapter / name).write_bytes(name.encode())
        monkeypatch.setitem(worker.PINS, name, hashlib.sha256(name.encode()).hexdigest())
    ids = gym.validate(INPUT, gym.REQUEST_SHA)
    lengths = gym.check_replies(worker.GRPO_RAW / "grpo/replies.jsonl", ids)
    rows = [
        {
            "item_id": uid,
            "prompt_tokens": length,
            "completion_tokens": 1536,
            "finish_reason": "length",
            "seconds": 1.2,
            "response": None,
            "reasoning": None,
            "error": None,
            "seed": 0,
        }
        for uid, length in zip(ids, lengths, strict=True)
    ]

    def simulate(args, path, started, commit):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    monkeypatch.setattr(worker, "run_arm", Mock(side_effect=simulate))
    return tmp_path / "evals/gym-sft-1", rows


def test_success_and_exclusive_claim(simulation):
    folder, _ = simulation
    commit = Mock()
    worker.measure(REVISION, INPUT, time.monotonic(), commit)
    assert commit.call_count >= 2
    report = worker.audit(folder, REVISION)
    assert report["pairs"] == 120 and report["replies_sha256"]["grpo"] == worker.GRPO_SHA
    with pytest.raises(FileExistsError):
        worker.measure(REVISION, INPUT, time.monotonic())
    worker.run_arm.assert_called_once()
    with pytest.raises(ValueError, match="launch settings"):
        worker.audit(folder, "d" * 40)
    (folder / worker.REPLIES).write_text("{}\n")
    with pytest.raises(ValueError, match="checksums"):
        worker.audit(folder, REVISION)
    (folder / "finished.sha256").write_text(worker.checksums(folder, worker.FILES))
    with pytest.raises(ValueError, match="reply hash"):
        worker.audit(folder, REVISION)


@pytest.mark.parametrize("name", list(worker.PINS))
def test_every_checkpoint_file_is_required(simulation, name):
    folder, _ = simulation
    (gym.PROJECT / "checkpoints" / worker.ADAPTER / name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="digest"):
        worker.measure(REVISION, INPUT, time.monotonic())
    worker.run_arm.assert_not_called()
    assert (folder / "failed.sha256").is_file()


@pytest.mark.parametrize("corruption", ["cutoff", "short", "retry", "order", "error"])
def test_reject_partial_runs(simulation, corruption):
    folder, rows = simulation
    if corruption == "short":
        rows.pop()
    elif corruption == "order":
        rows.reverse()
    else:
        rows[0].update(
            {"cutoff": {"completion_tokens": 2}, "retry": {"attempts": 2}, "error": {"error": "failed"}}[corruption]
        )
    with pytest.raises(ValueError):
        worker.measure(REVISION, INPUT, time.monotonic())
    assert (folder / worker.REPLIES).exists() and (folder / "failed.sha256").exists()
    assert not (folder / "finished.json").exists()
    with pytest.raises(ValueError, match="Failed"):
        worker.audit(folder, REVISION)


def test_grpo_is_only_read_during_local_audit(simulation, monkeypatch, tmp_path):
    folder, rows = simulation
    rows[0]["prompt_tokens"] += 1
    with monkeypatch.context() as isolated:
        isolated.setattr(worker, "GRPO_RAW", tmp_path / "unmounted")
        worker.measure(REVISION, INPUT, time.monotonic())
    with pytest.raises(ValueError, match="lengths"):
        worker.audit(folder, REVISION)
    monkeypatch.setattr(worker, "GRPO_SHA", "0" * 64)
    with pytest.raises(ValueError, match="GRPO reply hash"):
        worker.audit(folder, REVISION)


def test_deadline_includes_preflight_and_terminates_worker(monkeypatch, tmp_path):
    process = MagicMock()
    process.__enter__.return_value = process
    process.wait.side_effect = [subprocess.TimeoutExpired("fixture", 1), None]
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", popen)
    path = tmp_path / "replies.jsonl"
    commit = Mock()
    monkeypatch.setattr(time, "monotonic", Mock(side_effect=[12480, 12479, 12479, 12480]))
    with pytest.raises(TimeoutError):
        worker.run_arm(["fixture"], path, 0, commit)
    popen.assert_not_called()
    with pytest.raises(TimeoutError):
        worker.run_arm(["fixture"], path, 0, commit)
    assert process.wait.call_args_list[0].kwargs == {"timeout": 1}
    process.kill.assert_called_once()
    commit.assert_called_once()
