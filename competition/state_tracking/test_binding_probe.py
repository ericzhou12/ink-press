"""Checks for synthetic binding calibration pairs, null controls and exact scoring."""

import json
import re
from collections import Counter, defaultdict

import pytest

from .binding_probe import STYLES, rows, score


def _answers(items):
    return [
        {"item_id": r["item_id"], "response": json.dumps(r["expected"]), "finish_reason": "stop", "error": None}
        for r in items
    ]


def test_stable_shuffled_pairs_and_controls():
    items = rows()
    assert items == rows() and len(items) == len({r["item_id"] for r in items}) == 56
    assert len({r["messages"][1]["content"] for r in items}) == 56
    assert Counter(r["condition"] for r in items) == {"same": 24, "reverse": 24, "missing": 4, "unlabelled": 4}
    groups = defaultdict(list)
    for row in items:
        if row["pair_id"] is None:
            assert row["expected"].count(None) == (2 if row["condition"] == "unlabelled" else 1)
            continue
        groups[row["pair_id"]].append(row)
    assert len(groups) == 24
    assert Counter(r["style"] for r in items if r["pair_id"]) == dict.fromkeys(STYLES, 12)
    for first, second in groups.values():
        assert first["expected"] == second["expected"][::-1] != second["expected"]
        assert {first["condition"], second["condition"]} == {"same", "reverse"}
        note, query = first["messages"][1]["content"].splitlines()[1::2]
        other, order = second["messages"][1]["content"].splitlines()[1::2]
        assert query == order and re.findall(r"\d+", note) == re.findall(r"\d+", other)
        assert re.findall("[a-zA-Z]+", note) == re.findall("[a-zA-Z]+", other)[::-1]
        for row in (first, second):
            text = row["messages"][1]["content"].splitlines()[1]
            mapping = {}
            for chunk in text.split(", "):
                name = re.match(r"[A-Za-z]+", chunk)[0][0].lower()
                nums = list(map(int, re.findall(r"\d+", chunk)))
                if row["style"] == "equation":
                    assert nums[2] == nums[0] + (nums[1] if "+" in chunk else -nums[1])
                mapping[name] = nums[-1]
            assert [mapping[q[0]] for q in query.split(", ")] == row["expected"]


def test_perfect_and_position_only():
    items = rows()
    replies = _answers(items)
    result = score(items, reversed(replies))
    assert result["complete"] and result["correct"] == 56 and result["pairs_both_correct"] == 24
    assert result["controls_correct"] == 8
    for item, reply in zip(items, replies, strict=True):
        if item["condition"] == "reverse":
            reply["response"] = json.dumps(item["expected"][::-1])
    copy = score(items, replies)
    assert copy["ordered_correct"] == 24 and copy["unordered_correct"] == 48
    assert copy["pairs_both_correct"] == 0


@pytest.mark.parametrize("bad", ["null", "[1]", "[true, false]", "[12.0,24]", '["12",24]', "[1,2] extra", {}, None])
def test_strict_json_and_failures(bad):
    items = rows()
    replies = _answers(items)
    replies[0]["response"] = bad
    replies[1]["finish_reason"] = "length"
    replies[2]["error"] = "request failed"
    replies[3]["finish_reason"] = None
    result = score(items, replies)
    assert not result["complete"] and result["correct"] == 52
    assert result["invalid"] == 1 and result["cutoffs"] == 1 and result["errors"] == 2


def test_no_incomplete_or_repeated_records():
    items = rows()
    replies = _answers(items)
    for bad in (replies[:-1], replies + replies[:1], replies[:-1] + replies[:1]):
        with pytest.raises(ValueError, match="one reply"):
            score(items, bad)
    items[0]["expected"] = [999, 999]
    with pytest.raises(ValueError, match="roster"):
        score(items, replies)
