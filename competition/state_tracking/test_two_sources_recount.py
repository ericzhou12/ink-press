"""The independent recount of TWO-SOURCES-1: its key and layout from the displayed English, and the contrast."""

import hashlib
import json

import pytest

from . import two_sources, weight_roster
from .two_sources_recount import (
    KEY_SHA256,
    REQUESTS_SHA256,
    answer,
    arm,
    condition,
    contrast,
    layout,
    parse,
    recount,
    run,
    score,
)


@pytest.fixture(scope="module")
def requests() -> list[dict]:
    blob = weight_roster.project(two_sources.build())
    assert hashlib.sha256(blob).hexdigest() == REQUESTS_SHA256
    return [json.loads(line) for line in blob.splitlines()]


def reply(request: dict, text: str | None, tokens: int = 300, finish: str = "stop", **fields) -> dict:
    row = {"item_id": request["item_id"], "seed": 0, "response": text, "finish_reason": finish, "error": None}
    return {**row, "malformed": None, "completion_tokens": tokens, "prompt_tokens": 200, **fields}


def collection(requests: list[dict], rows: dict, tokens: int, wrong: tuple[str, ...] = ()) -> list[dict]:
    """Right replies of ``tokens`` tokens to every request, and a wrong number to the ids in ``wrong``."""
    return [reply(r, "0" if r["item_id"] in wrong else rows[r["item_id"]]["answer"], tokens) for r in requests]


def test_the_layout_is_ten_programs_with_a_one_source_and_a_two_source_question_in_four_versions(requests):
    rows = layout(requests)
    assert len(rows) == 80 and len({row["program"] for row in rows.values()}) == 10
    kinds = [row["condition"] for row in rows.values()]
    assert kinds.count("one_source") == kinds.count("two_sources") == 40
    key = "".join(f"{r['item_id']} {rows[r['item_id']]['answer']}\n" for r in requests)
    assert hashlib.sha256(key.encode()).hexdigest() == KEY_SHA256
    assert all(len(row["answer"]) == 2 for row in rows.values()), "the design says every answer has two digits"
    first = rows[requests[0]["item_id"]]["program"]
    with pytest.raises(ValueError, match="ten programs"):
        layout([r for r in requests if rows[r["item_id"]]["program"] != first])
    with pytest.raises(ValueError, match="four versions"):
        layout(requests[:-1])


def test_the_key_is_worked_out_from_the_six_sentence_forms():
    prompt = "\n".join(
        [
            "Initially, the a bin contains 10 units, the b bin contains 20 units, the c bin contains 3 units, "
            "the d bin contains 4 units, the e bin contains 5 units.",
            "1. 4 units leave the a bin and go to the c bin.",
            "2. The a bin and the b bin trade their whole contents.",
            "3. The d bin gives up 1 units.",
            "4. The e bin receives 2 units.",
            "5. The d bin is refilled or drained until it matches the a bin.",
            "6. The count in the c bin is multiplied by two.",
            "",
            "Once all steps are complete, how many units are in the a and d bins combined? Give just the number.",
        ]
    )
    start, steps, asked = parse(prompt)
    assert (len(start), len(steps), asked) == (5, 6, ("a", "d"))
    assert run(start, steps) == {"a": 20, "b": 6, "c": 14, "d": 20, "e": 7}
    assert answer(prompt) == 40 and condition(prompt) == "one_source"
    two = prompt.replace("the a and d bins", "the a and b bins")
    assert answer(two) == 26 and condition(two) == "two_sources"
    with pytest.raises(ValueError, match="moves by"):
        condition(
            prompt.replace("the a and d bins", "the a and c bins").replace(
                "6. The count in the c", "6. The count in the a"
            )
        )
    with pytest.raises(ValueError, match="unparsed step"):
        answer(prompt.replace("4. The e bin receives 2 units.", "4. The e bin is emptied."))
    with pytest.raises(ValueError, match="unexpected step line"):
        parse(prompt.replace("3. The d bin", "4. The d bin"))
    with pytest.raises(ValueError, match="sum question"):
        parse(prompt.replace("combined? Give just the number.", "together?"))


def test_a_reply_is_right_only_as_the_exact_number_after_a_normal_stop(requests):
    request = requests[0]
    assert score("42", reply(request, " 42\n")) == {"right": True, "cut_off": False, "tokens": 300}
    for text in ("42.", "The answer is 42", "43", "", None):
        assert not score("42", reply(request, text))["right"], text
    cut = score("42", reply(request, "42", finish="length"))
    assert (cut["right"], cut["cut_off"]) == (False, True)
    assert not score("42", reply(request, "42", malformed="no end of turn"))["right"]
    assert not score("42", reply(request, "42", error="timeout"))["right"]


def test_an_arm_needs_every_request_once_in_order_with_no_failed_request(requests):
    rows = layout(requests)
    replies = collection(requests, rows, 300)
    assert len(arm(rows, requests, replies)) == 80
    failed = [*replies[:-1], replies[-1] | {"error": "timeout"}]
    for broken in (replies[:-1], replies[::-1], [replies[0] | {"seed": 1}, *replies[1:]], failed):
        with pytest.raises(ValueError, match="one answered reply"):
            arm(rows, requests, broken)
    with pytest.raises(ValueError, match="different lengths"):
        recount(requests, replies, [replies[0] | {"prompt_tokens": 201}, *replies[1:]])


def test_the_contrast_is_the_change_with_two_sources_less_the_change_with_one(requests):
    rows = layout(requests)
    two = [i for i, row in rows.items() if row["condition"] == "two_sources"]
    one = [i for i, row in rows.items() if row["condition"] == "one_source"]
    release = collection(requests, rows, 400)
    even = recount(requests, release, collection(requests, rows, 240))
    assert even["contrast"] == 0 and set(even["contrast_without_each_program"].values()) == {0}
    assert even["two_sources"]["release"] == {
        "queries_solved": 10,
        "replies_right": 40,
        "cut_off": 0,
        "mean_generated_tokens": 400,
    }
    assert even["one_source"]["token_saving_both_right"] == pytest.approx(0.4)

    lost = recount(requests, release, collection(requests, rows, 240, wrong=(two[0],)))
    assert lost["contrast"] == -1
    assert (
        lost["two_sources"]["adapter"]["queries_solved"] == 9 and lost["two_sources"]["adapter"]["replies_right"] == 39
    )
    assert lost["two_sources"]["queries_only_release_solved"] == [rows[two[0]]["query"]]
    without = lost["contrast_without_each_program"]
    assert without[rows[two[0]]["program"]] == 0 and sorted(without.values()) == [-1] * 9 + [0]
    assert lost["two_sources"]["replies_both_right"] == 39

    both = recount(requests, release, collection(requests, rows, 240, wrong=(two[0], one[0])))
    assert both["contrast"] == 0, "a loss in each condition is no extra cost of the second source"
    gained = recount(requests, collection(requests, rows, 400, wrong=(one[0],)), collection(requests, rows, 240))
    assert gained["contrast"] == -1 and gained["one_source"]["queries_only_adapter_solved"] == [rows[one[0]]["query"]]
    scores = arm(rows, requests, release)
    assert contrast(rows, scores, scores) == 0
