"""Test the detached worker against temporary files without contacting Modal or loading a model."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("modal")
from . import rank_modal as worker  # noqa: E402

REVISION = "a" * 40


def test_registered_inputs(tmp_path, monkeypatch):
    audit = json.loads(worker.AUDIT.read_text())
    for arm in worker.rank_direction.ARMS:
        rows, record = worker.prepare(arm, tmp_path / arm)
        assert record["training_seed"] == 2
        assert record["data_sha256"] == audit["sha256"]
        assert record["rows_sha256"] == worker.sha(rows) == audit["sha256"][f"{arm}.jsonl"]
        assert record["validation_sha256"] == worker.sha(rows.with_suffix(".jsonl.validation"))
        assert record["validation_sha256"] == audit["sha256"]["validation.jsonl"]
        assert len(list(rows.parent.iterdir())) == 2
    audit["sha256"]["reversed.jsonl"] = "0" * 64
    changed = tmp_path / "audit.json"
    changed.write_text(json.dumps(audit))
    monkeypatch.setattr(worker, "AUDIT", changed)
    with pytest.raises(ValueError, match="registration"):
        worker.prepare("ordinary", tmp_path / "extra")
    assert not (tmp_path / "extra").exists()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    project = tmp_path / "state_tracking"
    for field, path in (("ROOT", tmp_path), ("PROJECT", project), ("DATA", project / "data")):
        monkeypatch.setattr(worker, field, path)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    for name in ("verify_host", "volume", "dataset", "train"):
        monkeypatch.setattr(worker, name, Mock())
    return project


def test_worker_and_start_marker(isolated, monkeypatch):
    name = "rank-direction-1-permuted"
    out = isolated / "evals" / name
    checkpoint = isolated / "checkpoints" / name / "checkpoint-71"

    def fake_train(**kwargs):
        assert kwargs == {"dataset": name, "run": name, "overrides": "--seed=2"}
        assert (out / "job.json").exists() and worker.volume.commit.call_count >= 2
        checkpoint.mkdir(parents=True)
        (checkpoint / "trainer_state.json").write_text('{"global_step":71, "max_steps":71}')
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            (checkpoint / filename).write_bytes(b"fixture")

    def fake_process(args):
        prompts = [json.loads(line) for line in (out / "inputs.jsonl").read_text().splitlines()]
        assert len(prompts) == 60 and all(set(p) == {"item_id", "messages"} for p in prompts)
        assert args[args.index("--adapter") + 1] == str(checkpoint)
        assert args[args.index("--retries") + 1] == "1"
        assert args[args.index("--max-tokens") + 1] == "768"
        assert args[args.index("--seeds") + 1] == "0"
        assert args[args.index("--concurrency") + 1] == "1"
        (out / "replies.jsonl").write_text(
            "".join(json.dumps({"item_id": p["item_id"], "seed": 0, "error": None}) + "\n" for p in prompts)
        )
        return nullcontext(SimpleNamespace(poll=lambda: 0, returncode=0))

    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=fake_process))
    worker.train.local.side_effect = fake_train
    worker._run("permuted", REVISION)
    worker.dataset.local.assert_called_once_with(rows=f"{name}-source/permuted.jsonl", name=name)
    record = json.loads((out / "training.json").read_text())
    assert record["steps"] == 71 and record["revision"] == REVISION
    assert record["checkpoint_sha256"]["adapter_model.safetensors"] == worker.sha(
        checkpoint / "adapter_model.safetensors"
    )
    report = json.loads((out / "report.json").read_text())
    assert report["adapter"] == str(checkpoint)
    assert report["generated"]["sha256"] == worker.sha(out / "items.jsonl")
    assert report["extra_body"] == {"reasoning_effort": "minimal"}
    end = json.loads((out / "finished.json").read_text())
    assert end["replies"] == 60 and end["timeout"] == 11800
    with pytest.raises(FileExistsError):
        worker._run("permuted", REVISION)
    assert worker.train.local.call_count == 1


def test_incomplete_training_stays_unscored(isolated):
    with pytest.raises(ValueError, match="registered"):
        worker._run("ordinary", "bad revision")
    with pytest.raises(ValueError, match="registered"):
        worker._run("shuffle-1", REVISION)
    worker.train.local.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        worker._run("reversed", REVISION)
    out = isolated / "evals/rank-direction-1-reversed"
    assert (out / "job.json").exists()
    assert not (out / "finished.json").exists()
    assert not (out / "report.json").exists()
    assert worker.volume.commit.call_count >= 3
    with pytest.raises(FileExistsError):
        worker._run("reversed", REVISION)


def test_collection_stops_before_deadline(isolated, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=lambda args: nullcontext(process)))
    times = iter([0, 11800 - 119])
    monkeypatch.setattr(worker, "time", SimpleNamespace(monotonic=lambda: next(times)))
    with pytest.raises(TimeoutError, match="preserve"):
        worker._collect_raw(["fixture"], isolated, 0, 11800)
    process.kill.assert_called_once()
    process.wait.assert_called_once_with()


def test_partial_replies_never_finish(isolated, monkeypatch):
    isolated.mkdir()
    prompts = [{"item_id": i} for i in range(60)]
    (isolated / "inputs.jsonl").write_text("".join(json.dumps(p) + "\n" for p in prompts))
    path = isolated / "replies.jsonl"
    path.write_text('{"item_id":0,"seed":0,"error":null}\n')
    process = SimpleNamespace(poll=lambda: 0, returncode=0)
    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=lambda args: nullcontext(process)))
    with pytest.raises(ValueError, match="Incomplete"):
        worker._collect_raw(["fixture"], isolated, worker.time.monotonic(), 11800)
    assert path.read_text() == '{"item_id":0,"seed":0,"error":null}\n'


def test_detached_entry_points_are_bound_to_their_arms(monkeypatch):
    assert worker.TIMEOUTS == {"ordinary": 10000, "permuted": 11800, "reversed": 13600}
    assert sum(worker.TIMEOUTS.values()) == 35400
    run = Mock()
    monkeypatch.setattr(worker, "_run", run)
    monkeypatch.setattr(worker, "os", SimpleNamespace(chdir=Mock()))
    for arm in worker.TIMEOUTS:
        getattr(worker, f"collect_{arm}").local(revision=REVISION)
        run.assert_called_once_with(arm, REVISION)
        run.reset_mock()
