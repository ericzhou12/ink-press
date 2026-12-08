"""Synthetic cases only. Do not consult the reward transfer answers."""

from copy import deepcopy

import pytest

from .reward_transfer_sensitivity import LIMIT, PRIMARY, SEPARATE, join, summarize


def panel():
    return {f"dev-gym-{task}-{i}": (task, True, 800) for task in sorted(PRIMARY | SEPARATE) for i in range(10)}


def test_early_error_gets_no_saving_and_rescue_counts():
    old = panel()
    new = old.copy()
    new["dev-gym-ab-0"] = ("ab", False, 10)
    new["dev-gym-ab-1"] = ("ab", True, 768)
    new["dev-gym-course_schedule-1"] = ("course_schedule", False, 2)
    old["dev-gym-count_bits-1"] = ("count_bits", False, LIMIT)
    r = summarize(new, old)
    assert r["ordinary_minus_permuted"] == {
        "questions": 100,
        "observed": -790 - 32 - 736,
        "full_cost_on_error": -32,
        "correct": 0,
        "correct_by_768": 1,
    }
    assert len(r["omit_two"]) == 45
    assert all(row["questions"] == 80 for row in r["omit_two"])
    assert all(row["observed"] == 0 for row in r["omit_two"] if set(row["excluded"]) == {"ab", "count_bits"})
    assert r["per_task"]["ab"]["full_cost_on_error"] == 704
    assert r["per_task"]["count_bits"]["full_cost_on_error"] == -736
    assert summarize(old, new)["ordinary_minus_permuted"]["observed"] == 1558


def test_grade_join_is_keyed_and_rejects_bad_metadata():
    expected = panel()
    ids = list(expected)
    replies = [
        {"item_id": k, "seed": 0, "error": None, "finish_reason": "stop", "completion_tokens": 800} for k in ids
    ]
    grades = [{"item_id": k, "seed": 0, "right": True, "task": expected[k][0]} for k in reversed(ids)]
    assert join(ids, replies, grades) == expected
    for edit in ({"right": 1}, {"seed": False}, {"task": "unknown"}, {"item_id": ids[0]}):
        bad = deepcopy(grades)
        bad[0].update(edit)
        with pytest.raises(ValueError):
            join(ids, replies, bad)
    for edit in (
        {"completion_tokens": True},
        {"finish_reason": "length", "completion_tokens": LIMIT},
        {"error": "fail"},
    ):
        bad = deepcopy(replies)
        bad[0].update(edit)
        with pytest.raises(ValueError):
            join(ids, bad, grades)
