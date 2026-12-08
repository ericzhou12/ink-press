"""Which base model the evaluation command loads: the recipe's pinned revision unless told otherwise."""

import re

import pytest

from .evaluate import release_of_recipe, resolve_model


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
