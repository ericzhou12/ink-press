"""Verify the bounds both by enumeration and by sorting the ten task effects."""

from itertools import combinations

import pytest

from .reward_transfer_sensitivity import PRIMARY
from .task_mix import bounds, comparisons

LOW = ("base_conversion", "basic_arithmetic", "chain_sum", "decimal_chain_sum", "spell_backward")


def test_robustness_and_counterexample():
    values = comparisons()
    for key, expected in {
        "grpo_vs_release": [(592, 11090, 252), (-994, 9263, 246), (-2, 2, 80)],
        "grpo_vs_sft": [(-432, 6928, 248), (-525, 5101, 243), (-3, 0, 0)],
        "ordinary_vs_permuted": [(1807, 12859, 252), (561, 12859, 252), (-1, 3, 161)],
    }.items():
        for field, (low, high, wins) in zip(
            ("tokens_saved", "credit_numerator", "more_correct"), expected, strict=True
        ):
            row = values[key][field]
            effects = sorted(row["per_task"].values())
            assert row["minimum"] == sum(effects[:5]) == low
            assert row["maximum"] == sum(effects[-5:]) == high
            assert row["positive"] == wins
            if field != "more_correct":
                assert row["minimum_subsets"] == [LOW] and not row["ties"]
    assert min(values["ordinary_vs_permuted"]["tokens_saved"]["per_task"].values()) == 88
    assert values["ordinary_vs_permuted"]["credit_numerator"]["per_task"]["spell_backward"] == -742
    assert {k: sum(row["tokens_saved"]["per_task"].values()) for k, row in values.items()} == {
        "grpo_vs_release": 11682,
        "grpo_vs_sft": 6496,
        "ordinary_vs_permuted": 14666,
    }
    for name, correct in [("grpo_vs_release", -2), ("grpo_vs_sft", -1), ("ordinary_vs_permuted", -1)]:
        assert sum(values[name]["more_correct"]["per_task"][t] for t in LOW) == correct
    sft = values["grpo_vs_sft"]

    def total(group, field):
        return sum(sft[field]["per_task"][t] for t in group)

    reversals = [g for g in combinations(PRIMARY, 5) if total(g, "tokens_saved") < 0]
    assert len(reversals) == 4 and all(total(g, "more_correct") < 0 for g in reversals)


def test_unchanged_arms_tie_and_controls_are_rejected():
    tasks = {t: {"questions": 10, "observed": 0, "full_cost_on_error": 0, "correct": 0} for t in PRIMARY}
    assert all(r["ties"] == 252 and r["positive"] == 0 for r in bounds(tasks).values())
    with pytest.raises(ValueError):
        bounds(tasks | {"course_schedule": tasks["ab"]})
    with pytest.raises(ValueError):
        bounds(tasks | {"ab": tasks["ab"] | {"questions": 9}})
