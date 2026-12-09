"""Offline checks of the blind paired collectors and their run receipts."""

import hashlib
import json
import runpy
import sys
import time
from functools import lru_cache
from pathlib import Path
from unittest.mock import Mock

import pytest

from . import panel_worker as worker
from . import two_sources, weight_roster
from .xrd_panel import blind_rows

REVISION = "c" * 40


@lru_cache
def inputs(panel):
    if panel == worker.TWO_SOURCES:
        return weight_roster.project(two_sources.build())
    if panel == worker.IFEVAL:
        return Path(panel.filename).read_bytes()
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in blind_rows()).encode()


@pytest.mark.parametrize(
    "panel,module", [(worker.XRD, "xrd"), (worker.IFEVAL, "ifeval"), (worker.TWO_SOURCES, "two_sources")]
)
def test_modal_scope(monkeypatch, tmp_path, panel, module):
    source = tmp_path / "inputs.jsonl"
    source.write_bytes(inputs(panel))
    monkeypatch.setenv("HALO_TWO_SOURCES_INPUT", str(source))
    monkeypatch.setenv("HALO_XRD_INPUT", str(source))
    modal = Mock()
    modal.App.return_value.function.return_value = lambda f: f
    image = modal.Image.from_registry.return_value.entrypoint.return_value.env.return_value
    image.add_local_file.return_value = image
    image.add_local_dir.return_value = image
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.delitem(sys.modules, "competition.state_tracking.panel_modal", raising=False)
    runpy.run_module(f"competition.state_tracking.{module}_modal")
    modal.App.assert_called_once_with(f"rex-halo-{panel.label}", include_source=False)
    options = modal.App.return_value.function.call_args.kwargs
    assert options["gpu"] == "H200" and options["timeout"] == panel.timeout and options["startup_timeout"] == 420
    assert options["retries"] == 0 and options["max_containers"] == 1
    assert options["cpu"] == (4, 4) and options["memory"] == (16384, 65536)
    assert options["env"]["HF_HUB_OFFLINE"] == "1"
    mounts = [str(call.args[0]) for call in image.add_local_file.call_args_list]
    assert [name for name in mounts if not name.endswith(".py")] == [
        str(source.resolve() if panel != worker.IFEVAL else Path(panel.filename).resolve())
    ]
    assert not any(
        Path(name).name == "two_sources.py"
        or "xrd_panel" in name
        or "ifeval_panel" in name
        or Path(name).name.startswith("test_")
        for name in mounts
    )


@pytest.fixture(params=[worker.XRD, worker.IFEVAL, worker.TWO_SOURCES])
def simulation(tmp_path, monkeypatch, request):
    panel = request.param
    monkeypatch.setattr(worker, "LATEST_START", time.time() + 1000)
    monkeypatch.setattr(worker.gym, "PROJECT", tmp_path)
    checkpoint = tmp_path / "checkpoints" / worker.gym.ADAPTERS["grpo"][0]
    checkpoint.mkdir(parents=True)
    for name in worker.WEIGHTS:
        (checkpoint / name).write_bytes(name.encode())
        monkeypatch.setitem(worker.WEIGHTS, name, hashlib.sha256(name.encode()).hexdigest())
    monkeypatch.setattr(worker.gym, "verify_host", lambda: None)
    data = inputs(panel)
    ids = worker.requests(panel, data)
    assert len(ids) == panel.count
    out = tmp_path / "evals" / panel.label
    committed = []

    def save():
        committed.append((out / "job.json").is_file())

    def infer(args, path, started, commit, **kwargs):
        assert committed and all(committed)
        limit = panel.arm_seconds[worker.ARMS.index(path.parent.name)] if panel.arm_seconds else panel.timeout
        assert kwargs == {"label": panel.label, "timeout": limit, "count": panel.count}
        assert args[args.index("--max-tokens") + 1] == str(panel.cap)
        assert args[args.index("--retries") + 1] == "1"
        assert ("--adapter" in args) == (path.parent.name == "grpo")
        fields = {
            "seed": 0,
            "error": None,
            "response": None,
            "reasoning": "test",
            "seconds": 0.01,
            "finish_reason": "length",
            "completion_tokens": panel.cap,
            "prompt_tokens": 24,
        }
        path.write_text("".join(json.dumps(dict(item_id=k, **fields)) + "\n" for k in ids))

    monkeypatch.setattr(worker.gym, "run_arm", infer)
    return panel, out, checkpoint, lambda: worker.measure(panel, REVISION, data, time.monotonic() - 4, save)


def test_immutable_collection(simulation):
    panel, out, _, run = simulation
    run()
    assert worker.audit(panel, out, REVISION)["pairs"] == panel.count
    with pytest.raises(FileExistsError):
        run()
    with pytest.raises(ValueError, match="registration"):
        worker.audit(panel, out, "f" * 40)
    with pytest.raises(ValueError, match="Unregistered"):
        worker.requests(panel, inputs(panel) + b"\n")


def test_no_inference_on_bad_processor(simulation):
    panel, out, checkpoint, run = simulation
    (checkpoint / "tokenizer.json").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="tokenizer"):
        run()
    assert (out / "failed.sha256").is_file() and not (out / "release").exists()
    with pytest.raises(FileExistsError):
        run()


@pytest.mark.parametrize("change", ["cap", "order", "missing", "prompt", "hash"])
def test_reject_invalid_archive(simulation, change):
    panel, out, _, run = simulation
    run()
    path = out / "grpo/replies.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "cap":
        rows[0]["completion_tokens"] = panel.cap - 1
    elif change == "order":
        rows.reverse()
    elif change == "missing":
        rows.pop()
    else:
        rows[0]["prompt_tokens"] += 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if change != "hash":
        (out / "finished.sha256").write_text(worker.receipt(out, worker.FILES))
    with pytest.raises(ValueError):
        worker.audit(panel, out, REVISION)


def test_late_launch_refused(simulation, monkeypatch):
    _, out, _, run = simulation
    monkeypatch.setattr(worker, "LATEST_START", 0)
    with pytest.raises(TimeoutError):
        run()
    assert not out.exists()
