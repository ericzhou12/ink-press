"""A model release must contain only the reviewed files, even on a second check."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from . import rehearsal_audit, stage_release

ARTICLE = "https://huggingface.co/spaces/example/article"


@pytest.fixture
def source(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    for pins in (rehearsal_audit.ADAPTER, rehearsal_audit.PROCESSOR):
        for name in pins:
            (checkpoint / name).write_bytes(name.encode())
            monkeypatch.setitem(pins, name, hashlib.sha256(name.encode()).hexdigest())
    (checkpoint / "trainer_state.json").write_text("{}")
    return checkpoint


def test_release_and_recheck(source, tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    receipt = stage_release.stage(source, root, ARTICLE)
    assert root.stat().st_mode & 0o077 == 0
    assert receipt == stage_release.verify(root, ARTICLE)
    assert receipt["training_rows"] == {"train": 282, "validation": 18}
    assert receipt["evaluation_rows"] == {"development": 60, "heldout": 60}
    assert len(receipt["sha256"]) == 14
    assert "adapter/trainer_state.json" not in receipt["sha256"]
    for name, digest in receipt["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    with pytest.raises(FileExistsError):
        stage_release.stage(source, root, ARTICLE)
    with pytest.raises(ValueError, match="model card"):
        stage_release.verify(root, ARTICLE + "-other")

    calls = []

    def load_dataset(path):
        calls.append(path)
        splits = {}
        for file in (root / path).glob("*.jsonl"):
            rows = [json.loads(line) for line in file.read_bytes().splitlines()]
            splits[file.stem] = SimpleNamespace(to_list=lambda rows=rows: rows)
        return splits

    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    assert stage_release.verify(root, ARTICLE, load=True) == receipt | {"loaded_with_datasets": True}
    assert calls == [str((root / name).resolve()) for name in ("training", "evaluation")]


def test_reject_changes_after_staging(source, tmp_path):
    root = tmp_path / "bundle"
    stage_release.stage(source, root, ARTICLE)
    for name in ("adapter/LICENSE", "adapter/README.md", "training/README.md", "evaluation/README.md"):
        path = root / name
        original = path.read_bytes()
        path.write_bytes(original + b" ")
        with pytest.raises(ValueError):
            stage_release.verify(root, ARTICLE)
        path.write_bytes(original)
    for name in ("adapter/optimizer.pt", "training/.env", "evaluation/notes.txt", "notes.txt"):
        path = root / name
        path.touch()
        with pytest.raises(ValueError):
            stage_release.verify(root, ARTICLE)
        path.unlink()
    for name in ("adapter/LICENSE", "adapter", "training", "evaluation"):
        path = root / name
        other = path.rename(tmp_path / path.name)
        path.symlink_to(other)
        with pytest.raises(ValueError, match="symlinks"):
            stage_release.verify(root, ARTICLE)
        path.unlink()
        other.rename(path)


def test_no_partial_release_on_failure(source, tmp_path, monkeypatch):
    root = tmp_path / "bundle"
    with pytest.raises(ValueError, match="outside"):
        stage_release.stage(source, source / "bundle", ARTICLE)
    with pytest.raises(ValueError, match="outside"):
        stage_release.stage(source, stage_release.REPO / "bundle", ARTICLE)
    with pytest.raises(ValueError, match="without access"):
        stage_release.stage(source, root, ARTICLE + "?token=dummy")

    def fail(*args, **kwargs):
        raise ValueError("Failed evaluation check")

    monkeypatch.setattr(stage_release.verify_eval_bundle, "verify", fail)
    with pytest.raises(ValueError, match="evaluation check"):
        stage_release.stage(source, root, ARTICLE)
    assert set(tmp_path.iterdir()) == {source}
