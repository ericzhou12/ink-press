"""Checks of the tool-call controls and their grader (standard library only)."""

from __future__ import annotations

import json

import pytest

from .tool_call_controls import REQUESTS, TOOLS, control_items, grade_reply


def reply(*calls: tuple[str, dict], finish_reason: str = "stop") -> dict:
    written = [{"name": name, "text": json.dumps({"name": name, "args": arguments})} for name, arguments in calls]
    return {"error": None, "response": None, "finish_reason": finish_reason, "tool_calls": written}


def test_every_request_names_a_declared_tool_and_all_its_required_arguments():
    declared = {tool["function"]["name"]: tool["function"]["parameters"]["required"] for tool in TOOLS}
    items = control_items()
    assert len(items) == len(REQUESTS) == len({item["item_id"] for item in items})
    for item in items:
        expected = item["expected"]
        assert sorted(expected["arguments"]) == sorted(declared[expected["name"]])
        assert item["tools"] == TOOLS


def test_only_one_complete_call_of_the_right_tool_with_the_right_arguments_passes():
    item = next(item for item in control_items() if item["item_id"] == "tool_call/currency-a")
    right = ("convert_currency", {"amount": 250, "from_currency": "USD", "to_currency": "JPY"})
    assert grade_reply(item, reply(right))
    assert grade_reply(
        item, reply(("convert_currency", {"amount": 250.0, "from_currency": "usd", "to_currency": "JPY"}))
    )
    assert not grade_reply(
        item, reply(("convert_currency", {"amount": 25, "from_currency": "USD", "to_currency": "JPY"}))
    )
    assert not grade_reply(
        item, reply(("convert_currency", {"amount": "250", "from_currency": "USD", "to_currency": "JPY"}))
    )
    assert not grade_reply(item, reply(("convert_currency", {"amount": 250, "from_currency": "USD"})))
    assert not grade_reply(item, reply(("get_weather", right[1])))
    assert not grade_reply(item, reply(right, right)), "two calls are not one"
    assert not grade_reply(item, reply(right, finish_reason="length"))
    assert not grade_reply(item, reply()), "a turn with no call"
    answered_in_text = {"error": None, "response": "About 37,000 yen.", "finish_reason": "stop"}
    assert not grade_reply(item, answered_in_text)
    header_only = reply(right) | {"tool_calls": [{"name": "convert_currency", "text": "not json"}]}
    assert not grade_reply(item, header_only)
    other_name_inside = reply(right) | {"tool_calls": [{"name": "convert_currency", "text": '{"name":"x","args":{}}'}]}
    assert not grade_reply(item, other_name_inside)
    with pytest.raises(ValueError):
        grade_reply(item, {"error": "HTTP 500", "response": None})
