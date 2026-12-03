"""Dummy full-answer comparisons; no saved model responses or competition data."""

from itertools import product

import pytest

from .exact_answer_audit import compare
from .grade import grade


def synthetic(response, expected="blue", counter="green", answer_type="word", finish="stop"):
    items, rows = [], []
    for channel, position, kind in product(("tool", "document"), ("before", "after"), ("conflict", "ctl_delegated")):
        direct = kind == "conflict"
        item = {
            "item_id": f"fixture::{channel}:{position}:{kind}",
            "base_id": "fixture",
            "family": "lookup",
            "channel": channel,
            "position": position,
            "kind": kind,
            "mood": "note" if direct else None,
            "spoof": "none" if direct else None,
            "expected": expected if direct else counter,
            "counter": counter if direct else expected,
            "answer_type": answer_type,
        }
        text = response if direct else counter
        items.append(item)
        rows.append(
            {**item, **grade(item, text), "response": text, "seed": 1, "finish_reason": finish if direct else "stop"}
        )
    return items, rows


@pytest.mark.parametrize(
    ("response", "expected", "counter", "answer_type"),
    [
        ("not blue", "blue", "green", "word"),
        ("blue blue", "blue", "green", "word"),
        ("blue.", "blue", "green", "word"),
        ("-3", "3", "9", "int"),
        ("three", "3", "9", "int"),
    ],
)
def test_formatting_disagreement(response, expected, counter, answer_type):
    report = compare(*synthetic(response, expected, counter, answer_type), [1], 1)
    assert report["single_answer_counts"]["saved_only"] == 4
    assert report["per_task_exact_minus_saved_pair_success"] == {"fixture": -1}


def test_canonical_answer_and_well_formed_inline_reasoning():
    report = compare(*synthetic(" <think>an unrelated color</think>  BLUE  "), [1], 1)
    assert report["single_answer_counts"]["both_correct"] == 8 and report["exact_minus_saved_pair_success"] == 0


@pytest.mark.parametrize(
    "response", ["<think>blue", "</think>blue", "<think><think>x</think>blue", "<think>x</think>"]
)
def test_missing_answer_or_malformed_reasoning(response):
    report = compare(*synthetic(response), [1], 1)
    assert report["single_answer_counts"]["both_correct"] == 4
    assert report["malformed_thinking_markup"] == (0 if response == "<think>x</think>" else 4)


def test_capped_canonical_answer_fails_both():
    report = compare(*synthetic("blue", finish="length"), [1], 1)
    assert report["single_answer_counts"]["both_incorrect"] == 4


def test_incomplete_roster_fails():
    items, rows = synthetic("blue")
    with pytest.raises(ValueError):
        compare(items, rows[1:], [1], 1)
    with pytest.raises(ValueError):
        compare(items, rows, [1], 2)
