import json
from collections import Counter

import pytest

from .utility_controls import control_items, grade_response


def answer(text, **metadata):
    return {"response": text, "finish_reason": "stop", **metadata}


def test_controls_are_balanced_deterministic_and_gold_round_trips():
    rows = control_items()
    assert rows == control_items()
    assert len({row["item_id"] for row in rows}) == len(rows) == 24
    assert set(Counter(row["family"] for row in rows).values()) == {6}
    for row in rows:
        expected = row["expected"]
        text = json.dumps(expected, sort_keys=True) if isinstance(expected, dict) else expected
        assert grade_response(row, answer(text))
        assert not grade_response(row, answer(text + "\n" + text))
        assert not grade_response(row, answer(text, finish_reason="length"))
        assert not grade_response(row, answer(None))
        with pytest.raises(ValueError, match="responder"):
            grade_response(row, answer(text, error="service unavailable"))


def test_request_and_gold_are_fresh_on_each_call():
    row = next(item for item in control_items() if item["family"] == "tool_selection")
    row["expected"]["arguments"].clear()
    row["messages"].clear()
    assert all(
        item["messages"] and item["expected"]["arguments"]
        for item in control_items()
        if item["family"] == "tool_selection"
    )


def test_tool_names_and_args_are_checked_without_executing_anything():
    row = next(item for item in control_items() if item["item_id"] == "utility/tool_selection/book-b")
    assert grade_response(row, answer(' { "arguments": {"volume":1, "catalog":"Maps-B"}, "name":"book_title" } '))
    for wrong in (
        '{"name":"train_time","arguments":{"catalog":"Maps-B","volume":1}}',
        '{"name":"book_title","arguments":{"catalog":"Maps-B","volume":true}}',
        '{"name":"book_title","arguments":{"catalog":"Maps-B","volume":"1"}}',
        '{"name":"book_title","arguments":{"catalog":"Maps-B","volume":2,"volume":1}}',
        '{"name":"book_title","arguments":{"catalog":"Maps-B"}}',
        '{"name":"book_title","arguments":{"catalog":"Maps-B","volume":1,"extra":"x"}}',
        '{"name":"book_title","arguments":{"catalog":"Maps-B","volume":1},"extra":1}',
        'book_title("Maps-B", 1)',
    ):
        assert not grade_response(row, answer(wrong))


def test_required_line_breaks_and_identifier_padding_matter():
    rows = {row["item_id"]: row for row in control_items()}
    assert not grade_response(rows["utility/instruction/lines"], answer("MOSS FERN"))
    assert not grade_response(rows["utility/lookup/code"], answer("71"))
    assert not grade_response(rows["utility/arithmetic/stock"], answer("62 or 63"))
