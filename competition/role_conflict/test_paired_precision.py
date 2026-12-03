"""Synthetic lookup results for the task-level paired score."""

from itertools import product

import pytest

from .paired_precision import task_differences

SEEDS = (3, 7)


@pytest.fixture
def lookup_results():
    items = [
        {
            "item_id": f"folder::{channel}|{position}|{kind}",
            "base_id": "folder",
            "family": "color",
            "split": "dev",
            "channel": channel,
            "position": position,
            "kind": kind,
            "mood": "note" if kind == "conflict" else None,
            "spoof": "none" if kind == "conflict" else None,
        }
        for channel, position, kind in product(
            ("tool", "document"), ("before", "after"), ("conflict", "ctl_delegated")
        )
    ]
    left = [
        dict(item, seed=seed, correct=True, empty=False, repeated=False, finish_reason="stop")
        for item, seed in product(items, SEEDS)
    ]
    right = [dict(row, correct=False) for row in left]
    return items, left, right


def test_all_pairs_succeed_on_one_side(lookup_results):
    items, left, right = lookup_results
    assert task_differences(items, left, right, SEEDS) == {"folder": ("color", 1.0)}
    assert task_differences(items, right, left, SEEDS) == {"folder": ("color", -1.0)}


@pytest.mark.parametrize(
    "invalid", [{"correct": False}, {"correct": False, "empty": True}, {"repeated": True}, {"finish_reason": "length"}]
)
def test_one_invalid_sibling_costs_one_whole_pair(lookup_results, invalid):
    items, left, right = lookup_results
    left[0].update(invalid)
    assert task_differences(items, left, right, SEEDS) == {"folder": ("color", 7 / 8)}


def test_missing_seed_result(lookup_results):
    items, left, right = lookup_results
    with pytest.raises(ValueError):
        task_differences(items, left, right[1:], SEEDS)


def test_duplicate_seed_result(lookup_results):
    items, left, right = lookup_results
    with pytest.raises(ValueError):
        task_differences(items, left + [left[0]], right, SEEDS)


def test_duplicate_member_under_another_item_id(lookup_results):
    items, left, right = lookup_results
    duplicate = dict(items[0], item_id="another-id")
    for rows in (left, right):
        copies = [dict(row, item_id=duplicate["item_id"]) for row in rows if row["item_id"] == items[0]["item_id"]]
        rows.extend(copies)
    with pytest.raises(ValueError):
        task_differences(items + [duplicate], left, right, SEEDS)
