"""Check the conservative proof without reading any held-out replies."""

from itertools import product

import pytest

from .missing_budgets import REPORT, margin, report, total


def test_frozen_aggregate_accounting():
    data = report()
    arms = data["arms"]
    assert arms["release"]["token_range"] == [24440, 29048]
    assert arms["grpo"]["token_range"] == [13998, 17070]
    assert arms["sft"]["token_range"] == [23616, 23616]
    base, sft = (data["grpo_vs"][key] for key in ("release", "sft"))
    assert base["minimum_tokens_saved"] == 7370
    assert sft["minimum_tokens_saved"] == 6546
    assert base["fraction_saved_range"] == pytest.approx([7370 / 24440, 15050 / 29048])
    assert sft["fraction_saved_range"] == pytest.approx([6546 / 23616, 9618 / 23616])
    assert base["guaranteed_strict_lead_inclusive"] == [[256, 768]]
    assert sft["guaranteed_strict_lead_inclusive"] == [[192, 192], [256, 512]]
    assert list(base["minimum_lead_at_grid"].values()) == [-6, -5, 30, 38, 31, 8, 5, 1]
    assert list(sft["minimum_lead_at_grid"].values()) == [0, 1, 33, 36, 18, 4, -1, -1]


def test_margin_is_a_lower_bound_between_grid_points():
    # Each arm has one known completion between the endpoints and one missing.
    # A time of 6 represents a miss at every threshold in the example.
    a = {1: [1, 2], 5: [2, 3]}
    b = {1: [0, 1], 5: [1, 2]}
    for u, v, x, y in product(range(2, 6), range(2, 6), range(1, 7), range(1, 7)):
        for t in range(1, 6):
            actual = sum(s <= t for s in (1, u, x)) - sum(s <= t for s in (v, y))
            assert margin(a, b, t) <= actual
    assert [margin(a, b, t) for t in (1, 2, 5)] == [0, -1, 0]


def test_reject_changed_summary_or_fractional_count(tmp_path):
    changed = tmp_path / "readout.json"
    changed.write_bytes(REPORT.read_bytes() + b" ")
    with pytest.raises(ValueError, match="frozen"):
        report(changed)
    with pytest.raises(ValueError, match="integer"):
        total(0.125, 2)
