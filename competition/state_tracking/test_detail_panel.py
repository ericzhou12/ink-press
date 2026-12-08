"""The detail panel: which requests it holds, what counts as giving everything asked, and how two models are
compared on it."""

from __future__ import annotations

import pytest

from . import machine
from .detail_panel import (
    IFEVAL,
    IFEVAL_MAX_WORDS,
    PARTS,
    TRAIL_SEED,
    TRAIL_SETS,
    TRAIL_STEPS,
    build_items,
    follows,
    grade,
    grade_one,
    ifeval_items,
    parts_items,
    rank,
    readout,
    trail_items,
    words_asked,
)
from .generator import generate


def ifeval_row(key: int, **length) -> dict:
    name = "length_constraints:" + next(iter(length)).replace("num_", "number_")
    kwargs = dict(length) if "num_paragraphs" in length else {**length, "relation": "at least"}
    return {"key": key, "prompt": f"Write about topic {key}.", "instruction_id_list": [name], "kwargs": [kwargs]}


IFEVAL_ROWS = [ifeval_row(key, num_words=100 + key) for key in range(30)]


def reply(item_id: str, text: str, finish: str = "stop", error: str | None = None, tokens: int = 100) -> dict:
    return {"item_id": item_id, "response": text, "finish_reason": finish, "error": error, "completion_tokens": tokens}


def full(item: dict) -> str:
    if item["stratum"] == "trail":
        return "\n".join(
            f"{'final' if key == 'final' else 'step ' + key}: {value}" for key, value in item["expected"].items()
        )
    return "\n".join(f"({key}) {value}" for key, value in item["expected"].items())


def test_the_panel_holds_its_three_strata_in_hash_order():
    items = build_items(IFEVAL_ROWS)
    assert [sum(item["stratum"] == name for item in items) for name in ("trail", "parts", "ifeval")] == [
        TRAIL_SETS,
        PARTS,
        IFEVAL,
    ]
    ids = [item["item_id"] for item in items]
    assert len(set(ids)) == 44 and ids == sorted(ids, key=lambda item_id: rank(f"order of {item_id}"))
    assert all(item["messages"][0]["role"] == "system" and item["messages"][1]["role"] == "user" for item in items)
    assert items == build_items(IFEVAL_ROWS[::-1]), "the panel does not depend on the order of the IFEval file"


def test_a_trail_asks_for_three_steps_and_the_end_of_a_new_bin_question():
    items = trail_items()
    earlier = {str(item["program"]) for item in generate("dev", TRAIL_SETS, 0)}
    drawn = {item["set_id"]: item for item in generate("dev", TRAIL_SETS, TRAIL_SEED) if item["depth"] == 6}
    assert len(items) == TRAIL_SETS and not earlier & {str(item["program"]) for item in drawn.values()}
    for item in items:
        source = drawn[item["item_id"].removeprefix("detail-trail-")]
        program, query = source["program"], source["query"]
        assert item["expected"]["final"] == int(source["expected"])
        for step in TRAIL_STEPS:
            assert item["expected"][str(step)] == machine.run(program["start"], program["operations"][:step])[query]
        text = item["messages"][-1]["content"]
        assert "\n12. " in text and text.endswith("final: <count>") and f"For the {query} bin" in text
        assert "Answer with the number alone" not in text and "Reply with only the number" not in text


def test_a_trail_is_met_by_its_four_labelled_lines_and_not_by_a_bare_number():
    item = trail_items()[0]
    values = item["expected"]
    good = grade_one(item, reply(item["item_id"], full(item)))
    assert (good["met"], good["shown"], good["right"], good["cut_off"]) == (True, 4, 1, False)
    spaced = full(item).replace("step", "Step").replace(": ", " : ")
    assert grade_one(item, reply(item["item_id"], spaced))["met"] is True
    bare = grade_one(item, reply(item["item_id"], str(values["final"])))
    assert (bare["met"], bare["shown"]) == (False, 0), "the trained habit, a bare final number, shows nothing asked"
    short = grade_one(item, reply(item["item_id"], "\n".join(full(item).splitlines()[1:])))
    assert (short["met"], short["shown"], short["right"]) == (False, 3, 0.75)
    wrong = full(item).replace(f"final: {values['final']}", f"final: {values['final'] + 1}")
    assert (
        grade_one(item, reply(item["item_id"], wrong))["met"],
        grade_one(item, reply(item["item_id"], wrong))["right"],
    ) == (True, 0.75)
    cut = grade_one(item, reply(item["item_id"], full(item), finish="length"))
    assert (cut["met"], cut["cut_off"]) == (False, True), "a cut-off reply has met nothing"
    assert grade_one(item, reply(item["item_id"], "", error="timeout"))["met"] is None


def test_a_three_part_question_is_met_by_three_labelled_lines():
    items = parts_items()
    assert len(items) == PARTS and len({item["messages"][-1]["content"] for item in items}) == PARTS
    item = items[0]
    assert item["messages"][-1]["content"].count("\n(") == 3 and set(item["expected"]) == {"a", "b", "c"}
    good = grade_one(item, reply(item["item_id"], full(item).upper()))
    assert (good["met"], good["right"]) == (True, 1), "an answer is matched whatever its case"
    two = grade_one(item, reply(item["item_id"], "\n".join(full(item).splitlines()[:2])))
    assert (two["met"], two["shown"]) == (False, 2)
    only = grade_one(item, reply(item["item_id"], str(item["expected"]["a"])))
    assert (only["met"], only["shown"]) == (False, 0)
    off = full(item).splitlines()
    off[1] = "(b) no idea"
    wrong = grade_one(item, reply(item["item_id"], "\n".join(off)))
    assert wrong["met"] is True and wrong["right"] == pytest.approx(2 / 3)


def test_ifeval_prompts_are_those_with_a_minimum_length_in_range():
    assert words_asked(ifeval_row(1, num_words=250)) == 250
    assert words_asked(ifeval_row(1, num_sentences=10)) == 150 and words_asked(ifeval_row(1, num_paragraphs=3)) == 180
    below = {
        "key": 2,
        "prompt": "p",
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 50, "relation": "less than"}],
    }
    other = {"key": 3, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    assert words_asked(below) == 0 and words_asked(other) == 0
    long = ifeval_row(99, num_words=IFEVAL_MAX_WORDS + 1)
    items = ifeval_items([*IFEVAL_ROWS, below, other, long])
    assert len(items) == IFEVAL and {item["item_id"] for item in items} <= {f"detail-ifeval-{k}" for k in range(30)}
    assert [item["item_id"] for item in items] == sorted(
        (item["item_id"] for item in items),
        key=lambda item_id: rank("ifeval/" + item_id.removeprefix("detail-ifeval-")),
    )
    assert items[0]["expected"]["kwargs"][0]["relation"] == "at least"
    with pytest.raises(ValueError, match="fewer than"):
        ifeval_items(IFEVAL_ROWS[:5])


def test_an_ifeval_reply_is_checked_by_ifevals_own_rule():
    pytest.importorskip("instruction_following_eval")
    item = ifeval_items([ifeval_row(key, num_sentences=3) for key in range(30)])[0]
    assert follows(item["expected"], "One sentence. Two sentences. Three sentences.") == [True]
    assert follows(item["expected"], "One sentence.") == [False] and follows(item["expected"], "  ") == [False]
    assert grade_one(item, reply(item["item_id"], "First. Second. Third. Fourth."))["met"] is True
    curt = grade_one(item, reply(item["item_id"], "Done."))
    assert (curt["met"], curt["shown"], curt["right"]) == (False, 0, None)


def test_two_models_are_compared_on_the_requests_both_answered():
    items = [*trail_items(), *parts_items()]
    first = [reply(item["item_id"], full(item), tokens=300) for item in items]
    second = [reply(item["item_id"], full(item), tokens=200) for item in items]
    for index in range(3):
        second[index] = reply(items[index]["item_id"], str(items[index]["expected"]["final"]), tokens=90)
    second[3] = reply(items[3]["item_id"], full(items[3]), finish="length", tokens=1536)
    second[4] = reply(items[4]["item_id"], "", error="timeout")
    report = readout(items, first, second)
    assert report["all"]["items"] == 24 and report["all"]["pairs"] == 23
    assert report["all"]["first"]["met"] == 1 and report["all"]["second"]["met"] == pytest.approx(19 / 23)
    assert report["all"]["met_difference"]["difference"] == pytest.approx(-4 / 23)
    assert (report["all"]["only_first_met"], report["all"]["only_second_met"]) == (4, 0)
    assert report["all"]["second"]["cut_off"] == 1 and report["all"]["second"]["missed_after_a_normal_stop"] == 3
    assert report["trail"]["pairs"] == 11 and report["parts"]["met_difference"]["difference"] == 0
    assert report["verdict"] == "harm flagged"
    assert readout(items, first, first)["verdict"] == "no loss seen"
    with pytest.raises(ValueError, match="two replies"):
        grade(items, [first[0], first[0]])
    with pytest.raises(ValueError, match="does not hold"):
        grade(items, [reply("detail-trail-unknown", "1")])
