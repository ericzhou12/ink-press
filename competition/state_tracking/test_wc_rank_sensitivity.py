"""Check strict sign reversals against the empirical half-rank, including ties."""

from itertools import product

import pytest

from .wc_rank_sensitivity import audit, perturb


def sign(values, v):
    net = sum((other < v) - (other > v) for other in values)
    return (net > 0) - (net < 0)


def test_midrank_and_floor():
    for raw in product(range(4), repeat=4):
        if not raw[0]:
            continue
        for penalty in (None, 0, 1, 3):
            expected = (0 if penalty is None else max(1, raw[0] - penalty), *raw[1:])
            old = [sign(raw, v) for v in raw]
            new = [sign(expected, v) for v in expected]
            counts = perturb(list(raw), 0, penalty)
            assert counts["positive_to_negative"] == int(old[0] > 0 > new[0])
            assert counts["other_sign_flips"] == sum(a * b < 0 for a, b in zip(old[1:], new[1:], strict=True))
            assert counts["tied_with_existing_zero"] == int(penalty is None and 0 in raw)
            if penalty == 0:
                assert counts["changed_scores"] == 0
    with pytest.raises(ValueError):
        perturb([0, 9, 3], 0, 1)


def test_training_inputs_and_unchanged_lower_ranks():
    result = audit()
    assert result["training"] == {"groups": 282, "replies": 2256, "correct": 2253, "correct_at_floor": 2}
    arms = result["one_flag_at_a_time"]
    assert all(a["interventions"] == 2251 for a in arms.values())
    assert arms["veto"]["positive_to_negative"] == arms["veto"]["intervened_on_positive"] == 1116
    assert arms["veto"]["other_sign_flips"] == arms["veto"]["other_negative_to_positive"] == 1028
    assert arms["8"]["positive_to_negative"] == 189
    assert arms["1"]["positive_to_negative"] == 2
    assert arms["1"]["other_sign_flips"] == 0
