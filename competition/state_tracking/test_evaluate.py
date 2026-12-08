"""Which base model the evaluation command loads: the recipe's pinned revision unless told otherwise."""

import re
import sys
from types import SimpleNamespace

import pytest

from .evaluate import fetch_snapshot, release_of_recipe, resolve_model


@pytest.mark.parametrize("offline", [True, False])
def test_pinned_snapshot_is_anonymous_and_respects_offline_mode(monkeypatch, offline):
    def download(*, repo_id, revision, token, local_files_only):
        assert (repo_id, revision) == release_of_recipe()
        assert token is False
        assert local_files_only is offline
        return "snapshot"

    hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=offline), snapshot_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert fetch_snapshot(*release_of_recipe()) == "snapshot"


def test_explicit_other_model_keeps_hub_authentication_defaults(monkeypatch):
    def download(*, repo_id, revision, token, local_files_only):
        assert (repo_id, revision) == ("someone/another-model", "b" * 40)
        assert token is None and not local_files_only
        return "other"

    hub = SimpleNamespace(constants=SimpleNamespace(HF_HUB_OFFLINE=False), snapshot_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    assert fetch_snapshot("someone/another-model", "b" * 40) == "other"


def fetch(calls: list):
    def download(repo_id: str, revision: str) -> str:
        calls.append((repo_id, revision))
        return f"/cache/{repo_id}/{revision}"

    return download


def test_the_recipe_pins_the_release_at_one_commit():
    model, revision = release_of_recipe()
    assert model == "thinkingmachines/Inkling-2-Mini" and re.fullmatch(r"[0-9a-f]{40}", revision)


def test_the_recipes_model_is_loaded_at_its_pinned_revision_by_default():
    model, pinned = release_of_recipe()
    calls = []
    assert resolve_model(model, None, fetch(calls)) == (f"/cache/{model}/{pinned}", pinned)
    assert calls == [(model, pinned)], "the snapshot is fetched once, at the pinned commit and not at main"
    other = "0" * 40
    assert resolve_model(model, other, fetch(calls)) == (f"/cache/{model}/{other}", other)


def test_a_directory_is_taken_as_it_is_and_another_hub_name_needs_a_revision(tmp_path):
    calls = []
    assert resolve_model(str(tmp_path), None, fetch(calls)) == (str(tmp_path), None) and calls == []
    with pytest.raises(ValueError, match="has no revision"):
        resolve_model(str(tmp_path), "abc", fetch(calls))
    with pytest.raises(ValueError, match="give --model-revision"):
        resolve_model("someone/another-model", None, fetch(calls))
    assert resolve_model("someone/another-model", "abc", fetch(calls))[1] == "abc"
