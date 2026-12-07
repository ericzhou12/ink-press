"""Test the recorded intervention directly against the original training pool."""

import json
from pathlib import Path

import pytest

from . import rank_direction as rd
from .pool import complete_replies, grpo_rows, split_by_set
from .readout import is_right, load


def test_three_way_control(tmp_path):
    dest = tmp_path / "new"
    rd.build(dest)
    audit = json.loads((dest / "audit.json").read_text())
    frozen = json.loads((Path(__file__).parent / "results/rank-direction-1/audit.json").read_text())
    assert audit["training_seed"] == frozen["training_seed"] == 2
    assert audit["recipe_sha256"] == frozen["recipe_sha256"] == rd.digest(rd.RECIPE.read_bytes())
    assert audit["sha256"] == frozen["sha256"]
    for name, expected in frozen["sha256"].items():
        assert rd.digest((dest / name).read_bytes()) == expected
    items, replies = load(rd.POOL / "train_items.jsonl"), load(rd.POOL / "replies.jsonl")
    train, valid = split_by_set(items, grpo_rows(items, replies, "credit"), 3)
    assert load(dest / "ordinary.jsonl") == train
    assert len(valid) == 18 and valid == load(dest / "validation.jsonl")
    groups = complete_replies(items, replies)
    known = {item["item_id"]: item for item in items}
    donors = load(dest / "donors.jsonl")
    assert len(train) == len(donors) == 282
    for arm in rd.ARMS:
        for base, row, record in zip(train, load(dest / f"{arm}.jsonl"), donors, strict=True):
            uid = record["item_id"]
            assert base["item_id"] == uid
            order = record[arm]
            assert sorted(order) == list(range(8))
            assert row == base | {"rewards": [base["rewards"][i] for i in order]}
            correct = []
            for i, reply in enumerate(groups[uid]):
                if is_right(known[uid], reply):
                    correct.append((reply["completion_tokens"], reply["seed"], row["rewards"][i]))
                else:
                    assert order[i] == i and row["rewards"][i] == 0
            if arm == "reversed":
                assert [r for _, _, r in sorted(correct)] == sorted(r for _, _, r in correct)
        assert audit["all"][arm] == pytest.approx(frozen["all"][arm])
        assert audit["distinct_positive_all_correct"][arm]["groups"] == 215
    assert audit["fixed_incorrect_replies"] == 3
    assert audit["equal_length_groups"] == 63
    assert audit["reversed_split_ties_groups"] == 52
    with pytest.raises(FileExistsError):
        rd.build(dest)


def test_stop_before_output_if_recipe_changes(tmp_path, monkeypatch):
    path = tmp_path / "modified.yaml"
    path.write_text("seed: 5")
    monkeypatch.setattr(rd, "RECIPE", path)
    with pytest.raises(ValueError, match="recipe"):
        rd.build(tmp_path / "new")
    assert not (tmp_path / "new").exists()
