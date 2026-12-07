"""Reconstruct the complete SHUFFLE-1 control and check the comparison row by row."""

import json
from pathlib import Path

import pytest

from . import shuffle_reward
from .pool import complete_replies, grpo_rows, split_by_set
from .readout import is_right, load


def test_midrank_ties_and_symmetry():
    scores = shuffle_reward.quantile_scores([0, 0, 0.8, 1.0])
    assert scores == pytest.approx([-0.67448975, -0.67448975, 0.31863936, 1.15034938])
    assert shuffle_reward.quantile_scores([0.5, 0.5]) == [0, 0]


def test_frozen_control_only_changes_correct_rewards(tmp_path):
    dest = tmp_path / "rows"
    shuffle_reward.build(dest)
    frozen = Path(__file__).parent / "results" / "shuffle-1"
    assert (dest / "permutations.jsonl").read_bytes() == (frozen / "permutations.jsonl").read_bytes()
    actual = json.loads((dest / "audit.json").read_text())
    expected = json.loads((frozen / "audit.json").read_text())
    assert actual["sha256"] == expected["sha256"]
    items = load(shuffle_reward.POOL / "train_items.jsonl")
    replies = load(shuffle_reward.POOL / "replies.jsonl")
    groups = complete_replies(items, replies)
    known = {i["item_id"]: i for i in items}
    train, valid = split_by_set(items, grpo_rows(items, replies, "credit"), 3)
    assert valid == load(dest / "shuffle_rows.jsonl.validation")
    perm = load(dest / "permutations.jsonl")
    shuffled = load(dest / "shuffle_rows.jsonl")
    assert len(shuffled) == len(train) == 282
    for orig, control, record in zip(train, shuffled, perm, strict=True):
        uid = orig["item_id"]
        assert orig == control | {"rewards": orig["rewards"]}
        assert record["item_id"] == uid
        donors = record["donor_indices"]
        assert sorted(donors) == list(range(len(groups[uid])))
        assert control["rewards"] == [orig["rewards"][i] for i in donors]
        for i, reply in enumerate(groups[uid]):
            if not is_right(known[uid], reply):
                assert donors[i] == i and control["rewards"][i] == 0
    assert actual["wrong_fixed"] == 3
    assert actual["right_with_zero_credit"] == 2
    with pytest.raises(FileExistsError):
        shuffle_reward.build(dest)


def test_pool_change_rejected_before_writing(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_bytes((shuffle_reward.POOL / "manifest.json").read_bytes())
    (tmp_path / "train_items.jsonl").write_text("edited")
    monkeypatch.setattr(shuffle_reward, "POOL", tmp_path)
    with pytest.raises(ValueError, match="pool has changed"):
        shuffle_reward.build(tmp_path / "rows")
    assert not (tmp_path / "rows").exists()
