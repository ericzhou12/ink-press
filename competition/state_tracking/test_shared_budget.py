"""Compare the interval calculation with direct selection on each sealed pair."""

from itertools import permutations, product

import pytest

from .cutoff_replay import load
from .gym_paired_recount import Outcome
from .shared_budget import LIMIT, PRIMARY, curve, minimum, report


def direct(pairs, budget, first_cap):
    correct = 0
    for first, second in pairs:
        if not first.cutoff and first.tokens <= first_cap:
            correct += first.right
        elif not second.cutoff and second.tokens <= min(LIMIT, budget - first_cap):
            correct += second.right
    return correct


def test_endpoints_cutoffs_wrong_stops_and_ties():
    choices = [Outcome("x", ok, n, False) for ok in (False, True) for n in (1, 4, LIMIT)]
    choices.append(Outcome("x", False, LIMIT, True))
    for pair in product(choices, repeat=2):
        for budget in (0, 1, 4, 5, LIMIT, LIMIT + 1, LIMIT * 2):
            result = curve([pair], budget)
            for n in (0, 1, 3, 4, 5, LIMIT - 1, LIMIT):
                if n <= budget:
                    assert result[n] == direct([pair], budget, n)
    assert curve([(Outcome("x", False, 3, False), Outcome("x", True, 2, False))], 5) == [1, 1, 1, 0, 0, 0]
    wrong = Outcome("x", False, 2, False)
    good = Outcome("x", True, 3, False)
    assert minimum([(wrong, good)], 1) == {"budget": 3, "first": 0, "second": 3, "backups": 1, "tokens": 3}
    assert minimum([(good, wrong)], 1) == {"budget": 3, "first": 3, "second": 0, "backups": 0, "tokens": 3}
    assert minimum([(wrong, wrong)], 1) is None
    for bad in (-1, True, 2.5, LIMIT * 2 + 1):
        with pytest.raises(ValueError):
            curve([], bad)


def test_every_split_against_literal_replay():
    arms = load()
    for first, second in permutations(arms.values(), 2):
        pairs = [(v, second[k]) for k, v in first.items() if v.task in PRIMARY]
        assert len(pairs) == 100
        for total in (LIMIT, 1764, 1765, 2 * LIMIT):
            counts = [direct(pairs, total, t) for t in range(LIMIT + 1)]
            assert counts == curve(pairs, total)
            assert max(counts) <= (98 if total < 1765 else 99)
        limit = minimum(pairs, 99)
        if limit is not None:
            assert limit == {"budget": 1765, "first": 327, "second": 1438, "backups": 48, "tokens": 57945}
            assert direct(pairs, 1765, 327) == 99


def test_omission_sensitivity_and_single_models():
    data = report()
    assert data["single"] == {"release": 95, "grpo": 95, "sft": 98}
    assert all(not v["beats_best_single"] for v in data["splits"].values())
    assert {k: (v["half"], v["best"], v["ties_best_single"]) for k, v in data["splits"].items()} == {
        "release_then_sft": (86, 98, 150),
        "release_then_grpo": (90, 96, 0),
        "sft_then_release": (85, 98, 98),
        "sft_then_grpo": (90, 98, 98),
        "grpo_then_release": (88, 95, 0),
        "grpo_then_sft": (88, 98, 98),
    }
    assert [k for k, v in data["splits"].items() if v["minimum_to_beat_single"]] == ["release_then_sft"]
    assert data["splits"]["release_then_sft"] == {
        "half": 86,
        "best": 98,
        "ties_best_single": 150,
        "beats_best_single": 0,
        "minimum_to_beat_single": {"budget": 1765, "first": 327, "second": 1438, "backups": 48, "tokens": 57945},
    }
    for kind, count in (("question", 100), ("task", 10)):
        summary = data["omit_one_" + kind]
        assert summary["subsets"] == count
        (win,) = summary["improving_orders"]
        assert win["order"] == "release_then_sft" and win["omitted_task"] == "ab"
        assert win["best"] == win["best_single"] + 1
        assert win["beats_best_single"] == 52
    assert data["omit_one_question"]["improving_orders"][0]["omitted_lengths"] == {
        "release": 1197,
        "sft": 1438,
        "grpo": 867,
    }
