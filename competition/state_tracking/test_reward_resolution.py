"""Check the clipping boundary directly, including ties at the longest length and errors of any length."""

from itertools import permutations, product
from statistics import correlation, mean, pstdev

import pytest

from .reward_resolution import audit, binary_coverage, minimum_budget, shuffle_reference


def test_binary_coverage_matches_literal_rewards_including_ties_and_errors():
    for lengths in product((1, 2, 4), repeat=3):
        for correct in product((False, True), repeat=3):
            expected = [len({ok and n <= b for n, ok in zip(lengths, correct, strict=True)}) == 2 for b in range(6)]
            assert binary_coverage([(lengths, correct)], 5) == expected


def test_reference_matches_joint_enumeration_with_ties_and_unequal_group_sizes():
    groups = [([1, 2, 2], [4, 4, 7]), ([10, 16], [-2, 1])]
    lengths = [v - mean(x) for x, _ in groups for v in x]
    choices = [permutations([v - mean(y) for v in y]) for _, y in groups]
    values = [correlation(lengths, a + b) for a, b in product(*choices)]
    assert mean(values) == pytest.approx(0)
    assert shuffle_reference(groups) == pytest.approx(
        {"minimum_r": min(values), "maximum_r": max(values), "uniform_sd": pstdev(values)}
    )


def test_minimum_budget_matches_exhaustive_orderings():
    for lengths in product((1, 2, 4), repeat=3):
        for correct in product((False, True), repeat=3):
            values = [1 / n if ok else 0 for n, ok in zip(lengths, correct, strict=True)]
            if len(set(values)) == 1:
                with pytest.raises(ValueError):
                    minimum_budget(lengths, correct)
                continue
            boundary = minimum_budget(lengths, correct)
            for b in range(1, 7):
                reward = [max(0, 1 - n / b) if ok else 0 for n, ok in zip(lengths, correct, strict=True)]
                same = all((values[i] < values[j]) == (reward[i] < reward[j]) for i, j in product(range(3), repeat=2))
                assert same == (b >= boundary)


def test_submitted_pool_counts():
    result = audit()
    assert result["shuffle_reference"] == pytest.approx(
        {
            "minimum_r": -0.810014827,
            "maximum_r": 0.807582087,
            "uniform_sd": 0.022541593,
            "permuted_r": 0.019360330,
            "permuted_sd_from_zero": 0.858871419,
        }
    )
    assert result["groups"] == 282 and result["completions"] == 2256
    assert result["submitted_groups_with_contrast"] == 282
    assert result["binary_correct_within_limit"] == {
        "groups_with_contrast": {256: 70, 384: 157, 512: 27, 768: 4, 1536: 2},
        "maximum_groups": 187,
        "maximizing_limits": [313],
    }
    assert result["all_correct_groups"] == 280
    assert result["changed_groups_without_correctness"] == 2
    assert result["changed_scores_without_correctness"] == 14
    assert result["opposite_signs_without_correctness"] == 4
    assert result["wrong_positive_without_correctness"] == 2 and result["wrong"] == 3
    assert result["minimum_equivalent_integer_budget"] == 677
    assert result["groups_with_changed_ranks_by_budget"] == {384: 106, 512: 7, 640: 1, 676: 1, 677: 0, 768: 0, 1536: 0}
