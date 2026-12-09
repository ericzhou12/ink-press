"""Thresholds and failure handling for the frozen seed comparison, using synthetic completions."""

import pytest

from . import seed_stability_readout as report


@pytest.fixture
def panel():
    items = [{"item_id": str(i), "set_id": str(i // 6), "expected": "11", "length": 12} for i in range(36)]
    records = {
        name: [
            {
                "item_id": item["item_id"],
                "response": "11",
                "seed": 0,
                "finish_reason": "stop",
                "completion_tokens": 100 if name == "release" else 80,
                "error": None,
            }
            for item in items
        ]
        for name in report.ARMS
    }
    return items, records


def test_boundary_and_paired_interval(panel):
    _, rows = panel
    rows["seed3"][0]["response"] = "wrong"
    result = report._summary(*panel)
    assert result["consistent_on_sample"]
    assert result["common_successes"] == 35
    assert result["vs_release"]["seed3"]["losses"] == 1
    assert result["vs_release"]["seed0"]["credit_interval"] == pytest.approx([20 / 768] * 2)
    assert result["vs_release"]["seed3"]["common_fraction_saved"] == 0.2
    assert len(result["descriptive_sets"]) == 6
    assert all(group["fraction_saved"]["seed2"] == 0.2 for group in result["descriptive_sets"].values())


def test_one_token_over_threshold(panel):
    panel[1]["seed2"][4]["completion_tokens"] += 1
    result = report._summary(*panel)
    assert not result["consistent_on_sample"]
    assert result["vs_release"]["seed2"]["failed_conditions"] == ["saved_at_least_20_percent"]


def test_cutoffs_and_spurious_tools_are_losses(panel):
    rows = panel[1]
    rows["release"][0].update(finish_reason="length", completion_tokens=768)
    rows["seed3"][1]["malformed"] = "synthetic"
    rows["seed3"][2]["tool_calls"] = [{"name": "dummy"}]
    rows["seed3"][3]["response"] = "The answer is 11."
    result = report._summary(*panel)
    assert result["arms"]["release"]["cutoffs"] == 1
    assert result["common_successes"] == 32
    diff = result["vs_release"]["seed3"]
    assert (diff["gains"], diff["losses"]) == (1, 3)
    assert diff["failed_conditions"] == ["lost_at_most_one_net"]
    assert result["arms"]["seed3"]["mean_credit"] == pytest.approx((1 - 80 / 768) * 33 / 36)


def test_cutoff_savings_alone_fail(panel):
    rows = panel[1]
    for row in rows["seed0"]:
        row["completion_tokens"] = 100
    for row in rows["release"][:3]:
        row.update(finish_reason="length", completion_tokens=768)
    result = report._summary(*panel)
    assert result["vs_release"]["seed0"]["failed_conditions"] == ["shorter_on_common_successes"]


def test_empty_common_subset(panel):
    for row in panel[1]["release"]:
        row["response"] = None
    result = report._summary(*panel)
    assert result["common_successes"] == 0
    assert result["vs_release"]["seed0"]["common_fraction_saved"] is None
    assert not result["consistent_on_sample"]


def test_interval_resamples_sets(panel):
    rows = panel[1]
    for row in rows["seed2"][:6]:
        row["completion_tokens"] = 20
    result = report._summary(*panel)
    # The number of copies of the changed set has empirical 2.5% and 97.5% quantiles 0 and 3.
    assert result["vs_release"]["seed2"]["credit_interval"] == pytest.approx([20 / 768, 50 / 768])


def test_reject_partial_before_roster(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "checked_roster", lambda: pytest.fail("Scoring started before the audit"))
    with pytest.raises(FileNotFoundError):
        report.score(tmp_path)


def test_rebuild_matches_frozen_inputs():
    assert len(report.checked_roster()) == 36
