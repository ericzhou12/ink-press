import pytest

from .fixture_baseline import compare_conditions
from .inventory_transfer import dev_items
from .test_fixture_baseline import gold_rows

REFERENCE = "hosted base · direct"
CANDIDATE = "local trained · direct"


def compare(reference, candidate):
    return compare_conditions(reference, candidate, reference_label=REFERENCE, candidate_label=CANDIDATE)


def test_actual_condition_labels_and_reference_to_candidate_effect_by_wording():
    inventory = dev_items()
    row_to_fail = next(item["item_id"] for item in inventory if item["switch_required"] and item["wording"] == 1)
    reference, candidate = gold_rows(), gold_rows()
    for row in reference:
        if row["item_id"] == row_to_fail:
            row["response"] = "incorrect"
    for row in candidate:
        if row["item_id"] == "utility/lookup/code" and row["seed"] == 0:
            row["response"] = "71"
    report = compare(reference, candidate)
    assert set(report["conditions"]) == {REFERENCE, CANDIDATE}
    assert set(report["switch_by_wording"]) == {"selected_first", "background_first"}
    for name, lost in (("selected_first", 0), ("background_first", 3)):
        result = report["switch_by_wording"][name]
        assert result["expected"] == result["matched"] == result["candidate_correct"] == 48
        assert result["reference_correct"] == 48 - lost
        assert result["reference_only"] == 0 and result["candidate_only"] == lost
        assert result["candidate_minus_reference"] == pytest.approx(lost / 48)
        lower, upper = result["paired_cluster_bootstrap_95pct"]
        assert 0 <= lower <= result["candidate_minus_reference"] <= upper <= 1
    overall = report["comparisons"]["switch_required"]
    assert overall["reference_correct"] == 93 and overall["candidate_correct"] == 96
    assert overall["candidate_minus_reference"] == pytest.approx(3 / 96)
    lookup = report["comparisons"]["lookup"]
    assert lookup["reference_only"] == 1 and lookup["candidate_only"] == 0
    assert lookup["candidate_minus_reference"] == pytest.approx(-1 / 18)


def test_one_missing_candidate_member_withholds_only_affected_paired_estimates():
    lost_item = next(item["item_id"] for item in dev_items() if item["switch_required"] and item["wording"] == 0)
    candidate = [row for row in gold_rows() if (row["item_id"], row["seed"]) != (lost_item, 0)]
    report = compare(gold_rows(), candidate)
    assert report["conditions"][REFERENCE]["rows_missing"] == 0
    assert report["conditions"][CANDIDATE]["rows_missing"] == 1
    for group in (report["switch_by_wording"]["selected_first"], report["comparisons"]["switch_required"]):
        assert group["matched"] == group["expected"] - 1
        assert group["matched"] == group["reference_correct"] == group["candidate_correct"]
        assert group["candidate_minus_reference"] is None
        assert group["paired_cluster_bootstrap_95pct"] is None
    unaffected = report["switch_by_wording"]["background_first"]
    assert unaffected["matched"] == 48 and unaffected["candidate_minus_reference"] == 0


@pytest.mark.parametrize("labels", [("same", "same"), ("", "trained"), ("hosted", "  ")])
def test_condition_labels_must_distinguish_the_two_runs(labels):
    with pytest.raises(ValueError):
        compare_conditions([], [], reference_label=labels[0], candidate_label=labels[1])
