"""The staged evaluation questions: the files the archived runs scored, a card that names both and no upload."""

import hashlib
import json

import pytest

from . import stage_eval_sets as staging


def test_the_staged_files_are_the_questions_that_were_scored(tmp_path):
    out = tmp_path / "eval"
    lines = staging.stage(out, None)
    assert sorted(path.name for path in out.iterdir()) == ["README.md", "development.jsonl", "heldout.jsonl"]
    for name, (split, expected) in staging.FILES.items():
        blob = (out / name).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == expected and f"{expected}  {name}" in lines
        rows = [json.loads(line) for line in blob.decode().splitlines()]
        assert len(rows) == 60 and {row["split"] for row in rows} == {split}
        assert all({"messages", "expected", "program", "depth"} <= set(row) for row in rows)
    with pytest.raises(FileExistsError):
        staging.stage(out, None)


def test_the_card_names_both_files_and_takes_the_writeups_address():
    card = staging.contents()["README.md"]
    for name, (_, expected) in staging.FILES.items():
        assert f"path: {name}" in card and expected in card
    assert card.count(staging.PLACEHOLDER) == 1
    filled = staging.contents("https://huggingface.co/spaces/someone/page")["README.md"]
    assert staging.PLACEHOLDER not in filled and "Writeup: https://huggingface.co/spaces/someone/page" in filled


def test_a_changed_generator_is_refused(monkeypatch):
    monkeypatch.setitem(staging.FILES, "heldout.jsonl", ("heldout", "0" * 64))
    with pytest.raises(ValueError, match="not the ones that were scored"):
        staging.contents()


@pytest.mark.parametrize("address", ["", "https://example.org/\nprivate", "https://name@example.org/"])
def test_invalid_address_does_not_create_an_eval_bundle(tmp_path, address):
    with pytest.raises(ValueError, match="HTTPS"):
        staging.stage(tmp_path / "eval", address)
    assert not (tmp_path / "eval").exists()
