"""Protect split names and the exact rows used by the training recipe."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from . import stage_dataset as dataset


@pytest.fixture(scope="module")
def files():
    return dataset.contents()


def test_bundle_is_exact_and_never_overwrites(tmp_path, files):
    folder = tmp_path / "candidate"
    dataset.stage(folder, files)
    manifest = json.loads((dataset.HERE / "results/pool-st-1/manifest.json").read_bytes())
    pins = manifest["rows_built"]["grpo"]["sha256"]
    result = dataset.verify(folder, files)
    assert result["rows"] == {"train": 282, "validation": 18}
    assert result["sha256"]["train.jsonl"] == pins["grpo_rows.jsonl"]
    assert result["sha256"]["validation.jsonl"] == pins["grpo_rows.jsonl.validation"]
    assert (
        result["sha256"]["README.md"] == hashlib.sha256((dataset.HERE / "cards/dataset.md").read_bytes()).hexdigest()
    )
    with pytest.raises(FileExistsError):
        dataset.stage(folder, files)
    with pytest.raises(ValueError, match="outside"):
        dataset.stage(dataset.HERE / "candidate", files)


@pytest.mark.parametrize("damage", ["name", "extra", "bytes", "link"])
def test_reject_ambiguous_or_unexpected_files(tmp_path, files, damage):
    folder = tmp_path / "candidate"
    dataset.stage(folder, files)
    valid = folder / "validation.jsonl"
    if damage == "name":
        valid.rename(folder / "grpo_rows.jsonl.validation")
    elif damage == "extra":
        (folder / "replies.jsonl").touch()
    elif damage == "bytes":
        valid.write_bytes(files["train.jsonl"])
    else:
        valid.rename(tmp_path / "other")
        valid.symlink_to(tmp_path / "other")
    with pytest.raises(ValueError):
        dataset.verify(folder, files)


@pytest.mark.parametrize("problem", ["collapsed", "lost"])
def test_inference_must_preserve_splits_and_nested_rows(tmp_path, monkeypatch, files, problem):
    folder = tmp_path / "candidate"
    dataset.stage(folder, files)
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    loaded = {"train": SimpleNamespace(to_list=lambda: [])}
    if problem == "lost":
        loaded["validation"] = None
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda path: loaded))
    with pytest.raises(ValueError, match="splits|rows"):
        dataset.verify(folder, files, load=True)
