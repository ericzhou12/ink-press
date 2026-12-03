"""Checks of the default-effort smoke's grading and warnings (standard library only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from .default_effort_smoke import grade_replies, summarize, warnings
from .score import load_items

ITEMS = load_items(str(Path(__file__).parent / "results" / "general-default-1" / "inputs.jsonl"))


def right_reply(item: dict, **changes) -> dict:
    """A complete reply that passes ``item``, after a thinking message."""
    reply = {"item_id": item["item_id"], "seed": 0, "error": None, "finish_reason": "stop", "completion_tokens": 40}
    reply |= {"reasoning": "thinking", "first_kind": "thinking", "response": None}
    if item["family"] == "tool_call":
        expected = item["expected"]
        text = json.dumps({"name": expected["name"], "args": expected["arguments"]})
        reply["tool_calls"] = [{"name": expected["name"], "text": text}]
    elif item["family"] == "tool_selection":
        reply["response"] = json.dumps(item["expected"])
    else:
        reply["response"] = item["expected"]
    return reply | changes


def replies(**changed: dict) -> list[dict]:
    return [right_reply(item, **changed.get(item["item_id"], {})) for item in ITEMS]


def test_the_inputs_are_the_twenty_items_of_the_design():
    families = [item["family"] for item in ITEMS]
    assert len(ITEMS) == 20 and families.count("tool_call") == 8
    assert all(families.count(family) == 3 for family in ("instruction", "arithmetic", "lookup", "tool_selection"))


def test_a_model_that_passes_everything_raises_no_warning():
    graded = grade_replies(ITEMS, replies())
    summary = summarize(ITEMS, graded)
    assert all(counts["passed"] == counts["items"] for counts in summary["families"].values())
    assert sum(counts["opened_thinking"] for counts in summary["families"].values()) == 20 and summary["missing"] == 0
    assert warnings(graded, graded) == []


def test_each_warning_fires_at_the_threshold_the_design_fixes():
    reference = grade_replies(ITEMS, replies())
    wrong = {"response": "no", "tool_calls": []}
    tool_ids = [item["item_id"] for item in ITEMS if item["family"] == "tool_call"]
    text_ids = [item["item_id"] for item in ITEMS if item["family"] != "tool_call"]

    one_call_lost = grade_replies(ITEMS, replies(**{tool_ids[0]: wrong}))
    two_calls_lost = grade_replies(ITEMS, replies(**dict.fromkeys(tool_ids[:2], wrong)))
    assert warnings(reference, one_call_lost) == []
    assert warnings(reference, two_calls_lost) == ["tool-call items passed fell from 8 to 6"]

    two_texts_lost = grade_replies(ITEMS, replies(**dict.fromkeys(text_ids[:2], wrong)))
    assert warnings(reference, two_texts_lost) == ["utility items passed fell from 12 to 10"]

    unreadable = {"response": None, "reasoning": None, "tool_calls": [], "malformed": "token 3 opens no message"}
    one_malformed = grade_replies(ITEMS, replies(**{text_ids[0]: unreadable}))
    assert summarize(ITEMS, one_malformed)["families"]["instruction"]["malformed"] == 1
    assert warnings(reference, one_malformed) == ["1 malformed turns where the reference has none"]
    assert warnings(one_malformed, one_malformed) == []

    # the turn opened on text and thought afterwards: a thinking message somewhere is not an opening one
    no_thought = {"first_kind": "text"}
    two_direct = grade_replies(ITEMS, replies(**dict.fromkeys(text_ids[:2], no_thought)))
    three_direct = grade_replies(ITEMS, replies(**dict.fromkeys(text_ids[:3], no_thought)))
    assert warnings(reference, two_direct) == []
    assert warnings(reference, three_direct) == ["turns opening a thinking message fell from 20 to 17"]


def test_a_failed_request_is_missing_and_raises_no_warning_about_the_model():
    reference = grade_replies(ITEMS, replies())
    tool_ids = [item["item_id"] for item in ITEMS if item["family"] == "tool_call"]
    failed = dict.fromkeys(tool_ids[:3], {"error": "CUDA out of memory"})
    lost = grade_replies(ITEMS, replies(**failed))
    summary = summarize(ITEMS, lost)
    assert summary["missing"] == 3 and summary["families"]["tool_call"] == {
        "items": 8, "missing": 3, "passed": 5, "cut_off": 0, "malformed": 0, "opened_thinking": 5,
        "mean_completion_tokens": 40,
    }  # fmt: skip
    assert warnings(reference, lost) == [], "three failed requests are no drop of the model's"
    # a real drop among the items both answered is still seen
    wrong = {"response": "no", "tool_calls": []}
    assert warnings(reference, grade_replies(ITEMS, replies(**failed, **dict.fromkeys(tool_ids[3:5], wrong)))) == [
        "tool-call items passed fell from 5 to 3"
    ]


def test_a_cut_off_reply_fails_and_a_second_reply_to_an_item_is_refused():
    cut = summarize(ITEMS, grade_replies(ITEMS, replies(**{ITEMS[0]["item_id"]: {"finish_reason": "length"}})))
    assert cut["families"][ITEMS[0]["family"]]["cut_off"] == 1 and cut["families"][ITEMS[0]["family"]]["passed"] == 2
    with pytest.raises(ValueError):
        grade_replies(ITEMS, [*replies(), right_reply(ITEMS[0])])
    with pytest.raises(ValueError, match="seed 0 alone"):
        grade_replies(ITEMS, replies(**{ITEMS[0]["item_id"]: {"seed": 1}}))
    with pytest.raises(ValueError, match="first message"):
        grade_replies(ITEMS, replies(**{ITEMS[0]["item_id"]: {"first_kind": None}}))
    no_status = grade_replies(ITEMS, replies(**{ITEMS[0]["item_id"]: {"finish_reason": None}}))
    assert ITEMS[0]["item_id"] not in no_status, "a reply with no finish status is missing data"
