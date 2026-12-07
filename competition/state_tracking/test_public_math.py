"""The public math guard: which number a reply is graded on, which problems are chosen, and how two models are
compared on them."""

from __future__ import annotations

from decimal import Decimal

import pytest

from .public_math import (
    CLEAR,
    HARM,
    INSTRUCTION,
    build_items,
    by_source,
    candidates,
    final_number,
    grade,
    is_right,
    paired,
    place,
    rank,
    selection,
    verdict,
)

MATH500 = [
    {"unique_id": "test/algebra/1.json", "problem": "What is 6 times 7?", "answer": "42", "level": 1},
    {"unique_id": "test/algebra/2.json", "problem": "Halve 3.", "answer": "\\frac{3}{2}", "level": 2},
    {"unique_id": "test/algebra/3.json", "problem": "What is 2 minus 9?", "answer": "-7", "level": 3},
    {"unique_id": "test/algebra/4.json", "problem": "Name the interval.", "answer": "(0, 4)", "level": 4},
]
GSM8K = [
    {"index": 0, "question": "Ann has 1,000 beads and buys 234 more.", "answer": "1000 + 234 = 1234\n#### 1,234"},
    {"index": 1, "question": "Ben has 3 pens and loses 1.", "answer": "3 - 1 = 2\n#### 2"},
]


def reply(item_id: str, text: str, tokens: int = 100, finish: str = "stop", error: str | None = None) -> dict:
    return {
        "item_id": item_id,
        "seed": 0,
        "response": text,
        "completion_tokens": tokens,
        "finish_reason": finish,
        "error": error,
    }


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("The answer is 42.", "42"),
        ("So there are 1,234 beads", "1234"),
        ("\\boxed{-7}", "-7"),
        ("10-5=5", "5"),
        ("x = −3", "-3"),
        ("That makes 42.0", "42"),
        ("The points are (3, 4)", "4"),
        ("f(2)-3 leaves 9", "9"),
    ],
)
def test_a_reply_is_graded_on_its_last_number(text, number):
    assert final_number(text) == Decimal(number)


def test_a_reply_with_no_number_a_cut_off_one_and_a_failed_one():
    item = {"item_id": "gsm8k/1", "expected": "2"}
    assert final_number("I cannot tell.") is None
    assert is_right(item, reply("gsm8k/1", "He has 2 pens. 2")) is True
    assert is_right(item, reply("gsm8k/1", "He has 3 pens and loses 1")) is False
    assert is_right(item, reply("gsm8k/1", "I cannot tell.")) is False
    assert is_right(item, reply("gsm8k/1", "2", finish="length")) is False, "a cut-off reply is wrong"
    assert is_right(item, reply("gsm8k/1", "2", error="timeout")) is None, "a failed request is not graded"


def test_only_integer_answers_are_candidates_and_the_hash_orders_them():
    assert [record["expected"] for record in candidates("math500", MATH500)] == ["42", "-7"]
    assert [record["expected"] for record in candidates("gsm8k", GSM8K)] == ["1234", "2"]
    with pytest.raises(ValueError, match="no source named"):
        candidates("aime", [])

    items = build_items({"math500": MATH500, "gsm8k": GSM8K}, {"math500": 1, "gsm8k": 2})
    assert [item["item_id"] for item in items] == sorted((item["item_id"] for item in items), key=place)
    chosen = min(("math500/test/algebra/1.json", "math500/test/algebra/3.json"), key=rank)
    assert {item["item_id"] for item in items} == {chosen, "gsm8k/0", "gsm8k/1"}
    assert all(item["messages"][-1]["content"].endswith(INSTRUCTION) for item in items)
    assert items == build_items({"math500": MATH500[::-1], "gsm8k": GSM8K[::-1]}, {"math500": 1, "gsm8k": 2})
    with pytest.raises(ValueError, match="fewer than 3"):
        build_items({"math500": MATH500, "gsm8k": GSM8K}, {"math500": 3, "gsm8k": 2})


def test_the_selection_holds_no_problem_and_no_answer():
    items = build_items({"math500": MATH500, "gsm8k": GSM8K}, {"math500": 2, "gsm8k": 2})
    kept = selection(items)
    assert [set(row) for row in kept] == [{"item_id", "source", "request_sha256"}] * 4
    assert len({row["request_sha256"] for row in kept}) == 4
    changed = [dict(row, problem=row["problem"] + " ") for row in MATH500]
    other = selection(build_items({"math500": changed, "gsm8k": GSM8K}, {"math500": 2, "gsm8k": 2}))
    assert [row["item_id"] for row in other] == [row["item_id"] for row in kept]
    assert sum(a != b for a, b in zip(kept, other, strict=True)) == 2, "a changed problem changes its checksum"


def test_two_models_are_compared_on_the_items_both_answered():
    items = build_items({"math500": MATH500, "gsm8k": GSM8K}, {"math500": 2, "gsm8k": 2})
    right = {item["item_id"]: item["expected"] for item in items}
    first = [reply(item_id, answer, tokens=400) for item_id, answer in right.items()]
    second = [
        reply("math500/test/algebra/1.json", "41", tokens=100),
        reply("math500/test/algebra/3.json", "-7", tokens=100, finish="length"),
        reply("gsm8k/0", "1,234", tokens=200),
        reply("gsm8k/1", "", tokens=0, error="timeout"),
    ]
    assert by_source(items, first)["all"] == {
        "items": 4, "graded": 4, "failed": 0, "right": 1, "cut_off": 0, "mean_generated_tokens": 400,
    }  # fmt: skip
    assert by_source(items, second)["gsm8k"] == {
        "items": 2, "graded": 1, "failed": 1, "right": 1, "cut_off": 0, "mean_generated_tokens": 200,
    }  # fmt: skip

    report = paired(items, first, second)
    assert report["all"]["pairs"] == 3 and report["gsm8k"]["pairs"] == 1
    assert report["all"]["right"]["difference"] == pytest.approx(-2 / 3)
    assert report["all"]["generated_tokens"]["difference"] == pytest.approx(-800 / 3)
    assert (report["all"]["only_first_right"], report["all"]["only_second_right"]) == (2, 0)
    assert report["all"]["pairs_both_finished"] == 2
    assert report["all"]["right_both_finished"]["difference"] == pytest.approx(-1 / 2)
    assert report["math500"]["right"]["interval"] == [-1, -1]
    assert paired(items, second, first)["all"]["right"]["difference"] == pytest.approx(2 / 3)

    with pytest.raises(ValueError, match="two replies"):
        grade(items, [*first, first[0]])
    with pytest.raises(ValueError, match="does not hold"):
        grade(items, [reply("gsm8k/9", "1")])


def test_the_screen_flags_harm_clears_or_stays_open():
    assert verdict(HARM) == "harm flagged" and verdict(-0.5) == "harm flagged"
    assert verdict(CLEAR) == "no loss seen" and verdict(0.1) == "no loss seen"
    assert verdict((HARM + CLEAR) / 2) == "inconclusive"
