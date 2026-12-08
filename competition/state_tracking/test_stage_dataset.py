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


def test_writeup_changes_only_the_card_and_is_verified(tmp_path, files):
    address = "https://huggingface.co/spaces/someone/page"
    ready = dataset.contents(address)
    card = files["README.md"]
    assert card.count(b"WRITEUP_ADDRESS") == 1
    assert ready == files | {"README.md": card.replace(b"WRITEUP_ADDRESS", address.encode())}
    folder = tmp_path / "candidate"
    dataset.stage(folder, ready)
    dataset.verify(folder, ready)
    with pytest.raises(ValueError, match="README.md"):
        dataset.verify(folder, files)


@pytest.mark.parametrize("url", ["", "WRITEUP_ADDRESS", "https://user@host/", "https://host/\nextra", "https://"])
def test_invalid_article_link_is_refused(url):
    with pytest.raises(ValueError, match="HTTPS"):
        dataset.contents(url)


@pytest.mark.parametrize(
    "field",
    ["?token", "?a=1&X-Amz-Signature", "#access_token", "#/page?api%5Fkey", "?sig", "?__sign", "?key", "#JWT"],
)
def test_card_rejects_access_parameters_without_printing_the_value(field):
    sample = "example-only"
    with pytest.raises(ValueError, match="without access") as caught:
        dataset.contents(f"https://example.org/article{field}={sample}")
    assert sample not in str(caught.value)


def test_public_article_can_still_link_to_a_section():
    url = "https://example.org/article?lang=en#token-budget"
    assert url.encode() in dataset.contents(url)["README.md"]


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
