"""Synthetic outcome data only, with no questions, replies or grades from either study."""

import pytest

from .gym_paired_recount import PRIMARY, SEPARATE, Outcome, recount, side


def panel(n):
    return {
        f"dev-gym-{task}-{i}": Outcome(task, True, n, False) for task in sorted(PRIMARY | SEPARATE) for i in range(10)
    }


def test_boundary_conditions_and_separate_controls():
    a, b = panel(768), panel(769)
    for i in range(2):
        a[f"dev-gym-ab-{i}"] = Outcome("ab", False, 768, False)
    b["dev-gym-course_schedule-1"] = Outcome("course_schedule", False, 1536, True)
    r = recount(a, b, reward_study=True)
    p = r["primary"]
    assert p["passed"] and p["interval"] == [-1, -1] and p["correct_by_768"] == [98, 0]
    assert p["second"]["against_normal_error"] == 2 and p["second"]["against_cutoff"] == 0
    assert r["separate_controls"]["first"]["against_cutoff"] == 1
    assert r["omit_binary_alternation_and_string_splitting"]["n"] == 80
    a["dev-gym-ab-2"] = Outcome("ab", False, 768, False)
    assert not recount(a, b, reward_study=True)["primary"]["passed"]
    assert not recount(b, b, reward_study=False)["primary"]["passed"]


def test_paired_resampling_direction_and_empty_shared_subset():
    a, b = panel(500), panel(500)
    for i in range(10):
        a[f"dev-gym-string_splitting-{i}"] = Outcome("string_splitting", False, 100, False)
    r = recount(dict(reversed(list(a.items()))), b, reward_study=False)
    assert r["first_minus_second"] == ["grpo", "sft"]
    assert r["primary"]["mean_delta"] == -40
    assert r["primary"]["mean_delta_both_right"] == 0
    assert r["tasks"]["string_splitting"]["mean_delta_both_right"] is None
    assert r["omit_binary_alternation_and_string_splitting"]["mean_delta"] == 0
    # The endpoint resamples contain 16 and 5 changed items, each contributing -4 to the mean.
    assert r["primary"]["interval"] == [-64, -20]
    assert not r["primary"]["passed"]
    assert recount(b, a, reward_study=False)["primary"]["interval"] == [20, 64]
    a.popitem()
    with pytest.raises(ValueError, match="Unpaired"):
        recount(a, b, reward_study=False)


def test_normal_stop_at_limit_is_not_a_cutoff():
    data = panel(1536)
    replies = [
        {"item_id": uid, "seed": 0, "completion_tokens": 1536, "finish_reason": "stop", "error": None} for uid in data
    ]
    grades = [{"item_id": uid, "task": x.task, "seed": 0, "right": False} for uid, x in reversed(list(data.items()))]
    replies[0]["finish_reason"] = "length"
    checked = side(list(data), replies, grades)
    assert sum(x.cutoff for x in checked.values()) == 1
    with pytest.raises(ValueError, match="Incomplete"):
        side(list(data), replies, grades[:-1])
