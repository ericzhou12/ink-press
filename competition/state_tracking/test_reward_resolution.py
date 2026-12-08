"""Check the clipping boundary directly, including ties at the longest length and errors of any length."""

from itertools import product

import pytest

from .reward_resolution import audit, minimum_budget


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
    assert result["groups"] == 282 and result["completions"] == 2256
    assert result["all_correct_groups"] == 280
    assert result["changed_groups_without_correctness"] == 2
    assert result["changed_scores_without_correctness"] == 14
    assert result["opposite_signs_without_correctness"] == 4
    assert result["wrong_positive_without_correctness"] == 2 and result["wrong"] == 3
    assert result["minimum_equivalent_integer_budget"] == 677
    assert result["groups_with_changed_ranks_by_budget"] == {384: 106, 512: 7, 640: 1, 676: 1, 677: 0, 768: 0, 1536: 0}
