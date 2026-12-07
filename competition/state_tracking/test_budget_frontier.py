"""Boundary tests and a cross-check against the existing development score."""

import json

import pytest

from .budget_frontier import DEV, analyze, archive, compare, frontier
from .readout import is_right


def test_exact_threshold_and_never_correct():
    rows = {
        ("one", 0): {"completion_tokens": 768, "response": "3", "finish_reason": "stop", "seconds": 2},
        ("two", 0): {"completion_tokens": 768, "response": "3", "finish_reason": "length", "seconds": 3},
    }
    items = {uid: {"expected": "3"} for uid, _ in rows}
    counts, summary = frontier(items, rows, list(rows))
    assert counts[767:] == [0, 1]
    assert summary["first_cap_95_percent"] is None
    assert frontier(items, rows, [("one", 0)])[1]["first_cap_95_percent"] == 768
    base = {k: v | {"prompt_tokens": 10} for k, v in rows.items()}
    rl = {k: v | {"completion_tokens": 5, "finish_reason": "stop"} for k, v in base.items()}
    result = compare(items, base, rl, list(rows))
    assert result["credit_numerators"] == {"both": 763, "gain": 763, "loss": 0, "neither": 0}
    assert result["inclusive_thresholds_grpo_vs_baseline"] == [[0, 4, "tied"], [5, 768, "ahead"]]


def test_pooled_area_and_seed_zero_crossing():
    items, arms = archive()
    result = analyze(items, arms)
    prior = json.loads((DEV / "readout-three-seeds.json").read_text())
    expected = prior["e-grpo-1 minus release, paired credit"]["all seeds"]["difference"]
    pooled = result["release_comparison"]
    assert sum(pooled["credit_numerators"].values()) / pooled["credit_denominator"] == pytest.approx(expected)
    assert pooled["outcomes"] == {"both": 176, "gain": 3, "loss": 1, "neither": 0}
    assert pooled["joint_successes_shorter"] == 176
    assert pooled["baseline"]["correct_at_cap"][256] == 17
    assert pooled["grpo"]["correct_at_cap"][256] == 145
    for sample in result["release_by_seed"].values():
        assert all(direction != "behind" for _, _, direction in sample["inclusive_thresholds_grpo_vs_baseline"])
    assert result["sft_comparison_seed_zero"]["inclusive_thresholds_grpo_vs_baseline"] == [
        [0, 164, "tied"],
        [165, 582, "ahead"],
        [583, 629, "tied"],
        [630, 768, "behind"],
    ]
    assert len(result["sensitivity_vs_release"]) == 10
    for sample in result["sensitivity_vs_release"].values():
        assert sample["within_set_gain_at_256"] > 0 and sample["excluding_set_minimum_gain"] == 0


def test_all_five_seed_zero_curves_and_sensitivity():
    items, arms = archive()
    report = analyze(items, arms)
    prior = json.loads((DEV / "readout.json").read_text())["models"]
    assert set(prior) == set(arms)
    for name, rows in arms.items():
        counts, _ = frontier(items, rows, [(uid, 0) for uid in items])
        for cap, proportion in prior[name]["right_within_cap"].items():
            assert counts[int(cap)] / len(items) == pytest.approx(proportion)
        assert sum(counts[:-1]) / (len(items) * 768) == pytest.approx(prior[name]["mean_credit"])
    assert report["leaders_seed_zero"] == [
        [0, 73, list(arms)],
        [74, 120, ["c2-sft-2"]],
        [121, 304, ["c1-sft-2"]],
        [305, 308, ["e-grpo-1", "c1-sft-2"]],
        [309, 582, ["e-grpo-1"]],
        [583, 629, ["e-grpo-1", "e-sft-2"]],
        [630, 768, ["e-sft-2"]],
    ]
    omissions = report["sole_grpo_lead_excluding_set_seed_zero"]
    assert len(omissions) == 10 and sum(not spans for spans in omissions.values()) == 2
    c1, rl = arms["c1-sft-2"], arms["e-grpo-1"]
    paired = report["scratchpad_comparisons_seed_zero"]["c1-sft-2"]
    assert paired["outcomes"]["both"] == 57
    common = [k for k in c1 if is_right(items[k[0]], c1[k]) and is_right(items[k[0]], rl[k])]
    assert len(common) == 57
    assert all(c1[k]["completion_tokens"] < rl[k]["completion_tokens"] for k in common)
