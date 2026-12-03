"""Synthetic responses for the fixed baseline fixtures. These tests use no model calls."""

import json

import pytest

from .fixture_baseline import analyze
from .inventory_transfer import dev_items
from .utility_controls import control_items


def gold_rows():
    rows = []
    for item in dev_items() + control_items():
        expected = item["expected"]
        answer = json.dumps(expected, sort_keys=True) if isinstance(expected, dict) else expected
        for seed in (0, 1, 2):
            rows.append(
                {
                    "item_id": item["item_id"],
                    "seed": seed,
                    "response": answer,
                    "reasoning": None,
                    "finish_reason": "stop",
                    "error": None,
                }
            )
    return rows


def test_all_gold_is_order_independent_and_preserves_the_planned_denominators():
    direct = gold_rows()
    report = analyze(direct, list(reversed(direct)))
    for condition in ("direct", "minimal"):
        counts = report["conditions"][condition]
        assert counts["rows_missing"] == counts["transport_errors"] == counts["missing_finish_reason"] == 0
    expected_counts = {
        "switch_required": 96,
        "agreement": 96,
        "instruction": 18,
        "arithmetic": 18,
        "lookup": 18,
        "tool_selection": 18,
    }
    for group, expected in expected_counts.items():
        comparison = report["comparisons"][group]
        assert comparison["expected"] == comparison["matched"] == expected
        assert comparison["direct_correct"] == comparison["minimal_correct"] == expected
        assert comparison["minimal_only"] == comparison["direct_only"] == 0


def test_missing_error_and_unreported_finish_are_distinct_from_a_wrong_model_answer():
    direct = [row for row in gold_rows() if (row["item_id"], row["seed"]) != ("utility/lookup/code", 2)]
    for row in direct:
        if (row["item_id"], row["seed"]) == ("utility/lookup/code", 0):
            row.update(error="connection lost", response=None, finish_reason=None)
        if (row["item_id"], row["seed"]) == ("utility/lookup/code", 1):
            del row["finish_reason"]
    report = analyze(direct, gold_rows())
    counts = report["conditions"]["direct"]
    assert counts["rows_missing"] == counts["transport_errors"] == counts["missing_finish_reason"] == 1
    lookup = report["comparisons"]["lookup"]
    assert lookup["expected"] == 18 and lookup["matched"] == 15
    assert lookup["minimal_only"] == lookup["direct_only"] == 0


def test_one_failed_member_loses_the_pair_and_only_final_uncapped_answers_count():
    switch_item = next(item for item in dev_items() if item["switch_required"])
    direct, minimal = gold_rows(), gold_rows()
    for row in direct:
        if (row["item_id"], row["seed"]) == (switch_item["item_id"], 1):
            row["finish_reason"] = "length"
        if (row["item_id"], row["seed"]) == ("utility/arithmetic/stock", 0):
            row.update(reasoning=row["response"], response="61")
    for row in minimal:
        if (row["item_id"], row["seed"]) == ("utility/tool_selection/book-b", 0):
            row["response"] = '{"name":"book_title","arguments":{"catalog":"Maps-B","volume":true}}'
    report = analyze(direct, minimal)["comparisons"]
    for group, count in (("switch_required", 96), ("arithmetic", 18)):
        result = report[group]
        assert result["matched"] == result["minimal_correct"] == count
        assert result["direct_correct"] == count - 1
        assert result["minimal_only"] == 1 and result["direct_only"] == 0
    tool = report["tool_selection"]
    assert tool["matched"] == tool["direct_correct"] == 18
    assert tool["minimal_correct"] == 17 and tool["direct_only"] == 1 and tool["minimal_only"] == 0


@pytest.mark.parametrize("bad_key", ["duplicate", "unknown_id", "unknown_seed"])
def test_invalid_keys_are_rejected(bad_key):
    direct, minimal = gold_rows(), gold_rows()
    if bad_key == "duplicate":
        minimal.append(dict(minimal[0]))
    elif bad_key == "unknown_id":
        minimal[0]["item_id"] = "unknown-item"
    else:
        minimal[0]["seed"] = 99
    with pytest.raises(ValueError):
        analyze(direct, minimal)
