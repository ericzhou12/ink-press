"""The fallback sees finish reasons only. No labels are used to decide when to switch."""

from collections import Counter

import pytest

from .cutoff_replay import replay, report
from .gym_paired_recount import Outcome


def test_no_oracle_and_no_third_call():
    first = {
        "a": Outcome("x", False, 40, False),
        "b": Outcome("x", False, 1536, True),
        "c": Outcome("x", True, 1536, False),
    }
    second = {
        "a": Outcome("x", True, 5, False),
        "b": Outcome("x", False, 1536, True),
        "c": Outcome("x", False, 1, False),
    }
    result = replay(first, second, {"x"})
    assert result == {
        "questions": 3,
        "correct": 1,
        "wrong_normal_stop": 1,
        "final_cutoffs": 1,
        "extra_calls": 1,
        "extra_tokens": 1536,
        "total_generated": 40 + 3 * 1536,
    }
    with pytest.raises(ValueError, match="Unpaired"):
        replay(first, {"a": second["a"]}, {"x"})
    with pytest.raises(ValueError, match="Unpaired"):
        replay(first, second | {"a": Outcome("y", True, 5, False)}, {"x"})


def test_all_policies_and_omissions():
    result = report()
    for split, count in [("primary", 100), ("controls", 20)]:
        assert len(result[split]) == 9
        for policy, v in result[split].items():
            base = result[split][policy.split("_then_")[0]]
            assert v["questions"] == v["correct"] + v["wrong_normal_stop"] + v["final_cutoffs"] == count
            assert v["total_generated"] == base["total_generated"] + v["extra_tokens"]
            assert v["extra_calls"] == (base["final_cutoffs"] if "_then_" in policy else 0)
    expected = {
        "release": (95, 1, 4, 47108),
        "sft": (98, 2, 0, 41922),
        "grpo": (95, 4, 1, 35426),
        "release_then_sft": (99, 1, 0, 51267),
        "release_then_grpo": (98, 2, 0, 49903),
        "grpo_then_sft": (95, 5, 0, 35630),
        "grpo_then_release": (95, 5, 0, 35824),
    }
    for label, values in expected.items():
        row = result["primary"][label]
        assert tuple(row[k] for k in ("correct", "wrong_normal_stop", "final_cutoffs", "total_generated")) == values
    controls = result["controls"]
    assert [controls[k]["correct"] for k in ("release", "release_then_sft", "sft", "sft_then_grpo", "grpo")] == [
        17,
        17,
        18,
        20,
        20,
    ]
    assert Counter(r["release_extra_right"] for r in result["omit_1"]) == {4: 8, 3: 1, 1: 1}
    assert Counter(r["release_extra_right"] for r in result["omit_2"]) == {4: 28, 3: 8, 1: 8, 0: 1}
    assert [r["omitted"] for r in result["omit_2"] if not r["release_extra_right"]] == [["ab", "string_splitting"]]
    assert all(r["grpo_extra_right"] == 0 for k in ("omit_1", "omit_2") for r in result[k])
