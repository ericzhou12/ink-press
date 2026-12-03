import pytest

from .inventory_transfer import dev_items
from .reading_stability import analyze


def gold_rows():
    return {
        (item["item_id"], seed): {
            "item_id": item["item_id"],
            "seed": seed,
            "response": item["expected"],
            "finish_reason": "stop",
            "error": None,
        }
        for item in dev_items()
        for seed in (0, 1, 2)
    }


def test_source_correctness_and_stability_require_matched_replies():
    rows = gold_rows()
    inventory = next(item["base_id"] for item in dev_items() if item["switch_required"])
    group = f"{inventory}/wording-1"
    # Three distinct failures at the same inventory on different seeds.
    rows[f"{group}/mention-1/field", 0]["response"] = "wrong"
    rows[f"{group}/mention-0/note", 1]["response"] = "wrong"
    for mention in (0, 1):
        for source in ("field", "note"):
            rows[f"{group}/mention-{mention}/{source}", 2]["response"] = "wrong"
    report = analyze(reversed(rows.values()))
    assert report["inventory_reply_status"]["expected_rows"] == report["inventory_reply_status"]["rows_present"] == 384
    selected = report["by_wording"]["selected_first"]
    assert selected["inventories"] == 8
    assert selected["four_answers"]["planned"] == selected["four_answers"]["all_four_correct"] == 24
    background = report["by_wording"]["background_first"]
    assert background["four_answers"] == {
        "planned": 24,
        "incomplete": 0,
        "all_four_correct": 21,
        "only_without_mention": 1,
        "only_with_mention": 1,
        "neither_pair_correct": 1,
    }
    for label, field_only, note_only in (("without_mention", 1, 0), ("with_mention", 0, 1)):
        assert background["source_pairs"][label] == {
            "planned": 24,
            "incomplete": 0,
            "both": 22,
            "field_only": field_only,
            "note_only": note_only,
            "neither": 1,
        }


def test_missing_replies_and_transport_failures_remain_distinct_from_graded_failures():
    rows = gold_rows()
    inventory = next(item["base_id"] for item in dev_items() if item["switch_required"])
    pair = f"{inventory}/wording-0/mention-0"
    del rows[f"{pair}/field", 0]
    rows[f"{pair}/note", 0]["finish_reason"] = "length"
    rows[f"{pair}/field", 1]["error"] = "transport error"
    del rows[f"{pair}/note", 1]["finish_reason"]
    rows[f"{pair}/note", 2]["finish_reason"] = "length"
    report = analyze(rows.values())
    assert report["inventory_reply_status"] == {
        "expected_rows": 384,
        "rows_present": 383,
        "rows_missing": 1,
        "transport_errors": 1,
        "missing_finish_reason": 1,
        "non_stop": 2,
    }
    selected = report["by_wording"]["selected_first"]
    assert selected["four_answers"]["planned"] == 24
    assert selected["four_answers"]["incomplete"] == 2
    assert selected["four_answers"]["only_with_mention"] == 1
    assert selected["four_answers"]["all_four_correct"] == 21
    assert selected["source_pairs"]["without_mention"]["field_only"] == 1
    assert selected["source_pairs"]["without_mention"]["incomplete"] == 2
    assert selected["source_pairs"]["with_mention"]["both"] == 24


def test_empty_file_retains_the_planned_groups_and_duplicate_rows_fail():
    for wording in analyze([])["by_wording"].values():
        assert wording["inventories"] == 8
        assert wording["four_answers"]["planned"] == wording["four_answers"]["incomplete"] == 24
        assert wording["four_answers"]["all_four_correct"] == 0
    rows = list(gold_rows().values())
    with pytest.raises(ValueError, match="Duplicate or unexpected"):
        analyze([*rows, rows[0]])
