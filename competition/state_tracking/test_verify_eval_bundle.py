"""Check the reader-facing evaluation bundle without any Hub calls."""

import json
import sys
from types import SimpleNamespace

import pytest

from . import stage_eval_sets, verify_eval_bundle


@pytest.fixture
def bundle(tmp_path):
    path = tmp_path / "evaluation"
    stage_eval_sets.stage(path, None)
    return path


def test_sorted_start_does_not_change_stored_prompts(bundle):
    report = verify_eval_bundle.verify(bundle)
    assert report["inference_field"] == "messages"
    assert set(report["splits"]) == {"development", "heldout"}
    for split in report["splits"].values():
        assert split == {"verified_messages": 60, "different_if_rendered_from_stored_order": 60}


@pytest.mark.parametrize("problem", ["merged", "reordered", "changed", "none"])
def test_loader_must_preserve_both_splits_and_every_row(bundle, monkeypatch, problem):
    rows = {p.stem: [json.loads(line) for line in p.read_text().splitlines()] for p in bundle.glob("*.jsonl")}
    if problem == "merged":
        rows = {"train": rows["development"] + rows["heldout"]}
    elif problem == "reordered":
        rows["heldout"].reverse()
    elif problem == "changed":
        rows["development"][0]["messages"][1]["content"] += " "
    loaded = {name: SimpleNamespace(to_list=lambda value=value: value) for name, value in rows.items()}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda path: loaded))
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(key, "1")
    if problem == "none":
        assert verify_eval_bundle.verify(bundle, load=True)["loaded"]
    else:
        with pytest.raises(ValueError, match="split names|Changed rows"):
            verify_eval_bundle.verify(bundle, load=True)


@pytest.mark.parametrize("problem", ["extra", "linked", "changed"])
def test_directory_must_match_staging(bundle, problem):
    path = bundle / "heldout.jsonl"
    if problem == "extra":
        (bundle / "train.jsonl").touch()
    elif problem == "linked":
        source = path.rename(bundle.parent / path.name)
        path.symlink_to(source)
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Expected only|Changed or linked"):
        verify_eval_bundle.verify(bundle)
