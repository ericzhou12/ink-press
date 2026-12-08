"""The detail panel: which requests it holds, what counts as giving what was asked, and when two models may be
compared on it."""

from __future__ import annotations

import json

import pytest

from competition.role_conflict.general_control_grading import frozen_items

from . import detail_panel, machine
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
    labelled_lines,
    load_roster,
    parts_items,
    problems,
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


def reply(item_id: str, text: str, finish: str = "stop", error: str | None = None, **fields) -> dict:
    row = {"item_id": item_id, "response": text, "finish_reason": finish, "error": error, "malformed": False}
    return {**row, "seed": 0, "completion_tokens": 100, "prompt_tokens": 50, **fields}


def full(item: dict) -> str:
    if item["stratum"] == "trail":
        labels = ["final" if key == "final" else f"step {key}" for key in item["expected"]]
        return "\n".join(f"{label}: {value}" for label, value in zip(labels, item["expected"].values(), strict=True))
    return "\n".join(f"({key}) {frozen_items()[control]['expected']}" for key, control in item["expected"].items())


def status(item: dict, text: str, **fields) -> str:
    return grade_one(item, reply(item["item_id"], text, **fields))["status"]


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
        assert item["expected"]["final"] == int(source["expected"]) and list(item["expected"]) == [
            "3",
            "6",
            "9",
            "final",
        ]
        for step in TRAIL_STEPS:
            assert item["expected"][str(step)] == machine.run(program["start"], program["operations"][:step])[query]
        text = item["messages"][-1]["content"]
        assert "\n12. " in text and text.endswith("final: <count>") and f"For the {query} bin" in text
        assert "Answer with the number alone" not in text and "Reply with only the number" not in text


def test_a_trail_is_met_only_by_its_four_lines_in_order_and_nothing_else():
    item = trail_items()[0]
    values = item["expected"]
    good = grade_one(item, reply(item["item_id"], full(item)))
    assert (good["status"], good["met"], good["covered"], good["coverage"], good["right"]) == ("met", True, True, 4, 1)
    assert status(item, full(item).replace("step", "Step").replace(": ", " : ") + "\n") == "met"
    for text in (
        "Here are the counts:\n" + full(item),
        full(item) + "\n" + full(item).splitlines()[0],
        "\n".join(reversed(full(item).splitlines())),
        full(item).replace("\n", "\n\n"),
    ):
        formatted = grade_one(item, reply(item["item_id"], text))
        assert (formatted["status"], formatted["met"], formatted["covered"]) == ("format", False, True), text
    bare = grade_one(item, reply(item["item_id"], str(values["final"])))
    assert (bare["status"], bare["coverage"]) == ("omission", 0), (
        "the trained habit, a bare number, shows nothing asked"
    )
    lines = full(item).splitlines()
    short = grade_one(item, reply(item["item_id"], "\n".join(lines[1:])))
    assert (short["status"], short["coverage"], short["right"]) == ("omission", 3, 0.75)
    assert status(item, "\n".join(["step 31: 5", *lines[1:]])) == "omission", "step 31 is not step 3 with the value 1"
    assert status(item, "\n".join([f"step 3 {values['3']}", *lines[1:]])) == "omission", "a label needs its colon"
    assert status(item, "\n".join(["step 3:", *lines[1:]])) == "omission", "a label needs a value"
    wrong = grade_one(item, reply(item["item_id"], "\n".join([*lines[:3], f"final: {values['final'] + 1}"])))
    assert (wrong["status"], wrong["right"]) == ("met", 0.75), "a wrong value is recorded and does not change the form"
    assert status(item, full(item), finish="length") == "cut_off"
    assert status(item, full(item), malformed=True) == "malformed"
    failed = grade_one(item, reply(item["item_id"], "", error="timeout"))
    assert (failed["status"], failed["met"]) == ("error", None)
    assert labelled_lines("trail", "final: -4\nnote") == [("final", "-4"), None]


def test_a_three_part_question_is_met_by_three_labelled_lines_and_scored_by_the_controls_own_grader():
    items = parts_items()
    assert len(items) == PARTS and len({item["messages"][-1]["content"] for item in items}) == PARTS
    controls = [control for item in items for control in item["expected"].values()]
    assert len(set(controls)) == 3 * PARTS and all(c.split("/")[1] in ("knowledge", "arithmetic") for c in controls)
    item = items[0]
    assert item["messages"][-1]["content"].count("\n(") == 3 and list(item["expected"]) == ["a", "b", "c"]
    good = grade_one(item, reply(item["item_id"], full(item)))
    assert (good["status"], good["right"]) == ("met", 1)
    lines = full(item).splitlines()
    assert status(item, "\n".join(lines[:2])) == "omission"
    assert status(item, "\n".join(["(a):", *lines[1:]])) == "omission", "a label alone answers nothing"
    assert status(item, frozen_items()[item["expected"]["a"]]["expected"]) == "omission"
    assert status(item, "Sure.\n" + full(item)) == "format"
    number = next(i for i in items if frozen_items()[i["expected"]["a"]]["expected"].isdecimal())
    value = frozen_items()[number["expected"]["a"]]["expected"]
    negated = [f"(a) not {value}", *full(number).splitlines()[1:]]
    hedged = grade_one(number, reply(number["item_id"], "\n".join(negated)))
    assert (hedged["status"], hedged["right"]) == ("met", pytest.approx(2 / 3)), "a number inside other words is wrong"
    pacific = next(i for i in items if "general/knowledge/pacific" in i["expected"].values())
    letter = next(key for key, control in pacific["expected"].items() if control == "general/knowledge/pacific")
    for name in ("Pacific", "Pacific Ocean", "the pacific ocean"):
        text = "\n".join(
            f"({key}) {name}" if key == letter else line
            for key, line in zip("abc", full(pacific).splitlines(), strict=True)
        )
        assert grade_one(pacific, reply(pacific["item_id"], text))["right"] == 1, name


def test_ifeval_prompts_are_those_with_a_minimum_length_in_range():
    assert words_asked(ifeval_row(1, num_words=250)) == 250
    assert words_asked(ifeval_row(1, num_sentences=10)) == 150 and words_asked(ifeval_row(1, num_paragraphs=3)) == 180
    names = ["length_constraints:number_words"]
    below = {
        "key": 2,
        "prompt": "p",
        "instruction_id_list": names,
        "kwargs": [{"num_words": 50, "relation": "less than"}],
    }
    other = {"key": 3, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    assert words_asked(below) == 0 and words_asked(other) == 0
    items = ifeval_items([*IFEVAL_ROWS, below, other, ifeval_row(99, num_words=IFEVAL_MAX_WORDS + 1)])
    assert len(items) == IFEVAL and {item["item_id"] for item in items} <= {f"detail-ifeval-{k}" for k in range(30)}
    keys = [item["item_id"].removeprefix("detail-ifeval-") for item in items]
    assert keys == sorted(keys, key=lambda key: rank(f"ifeval/{key}"))
    assert items[0]["expected"]["kwargs"][0]["relation"] == "at least"
    with pytest.raises(ValueError, match="fewer than"):
        ifeval_items(IFEVAL_ROWS[:5])


def test_an_ifeval_reply_is_checked_by_ifevals_own_rule_with_length_apart_from_the_rest():
    pytest.importorskip("instruction_following_eval")
    plain = ifeval_items([ifeval_row(key, num_sentences=3) for key in range(30)])[0]
    assert follows(plain["expected"], "One sentence. Two sentences. Three sentences.") == [True]
    assert follows(plain["expected"], "One sentence.") == [False] and follows(plain["expected"], "  ") == [False]
    curt = grade_one(plain, reply(plain["item_id"], "Done."))
    assert (curt["status"], curt["covered"], curt["right"]) == ("omission", False, None)
    assert status(plain, "First. Second. Third. Fourth.") == "met"
    expected = {
        "prompt": "Write about topic 7.",
        "instruction_id_list": ["length_constraints:number_sentences", "punctuation:no_comma"],
        "kwargs": [{"num_sentences": 3, "relation": "at least"}, {}],
    }
    two = {"item_id": "detail-ifeval-7", "stratum": "ifeval", "expected": expected}
    mixed = grade_one(two, reply(two["item_id"], "First, second. Third. Fourth."))
    assert (mixed["status"], mixed["met"], mixed["covered"]) == ("format", False, True)
    assert (mixed["length_followed"], mixed["other_followed"], mixed["coverage"]) == (True, False, 1)
    assert status(two, "Short, curt.") == "omission" and status(two, "One. Two. Three.") == "met"


def test_two_models_get_a_verdict_only_on_complete_matched_collections(monkeypatch):
    monkeypatch.setattr(detail_panel, "IFEVAL", 0)  # a whole panel of the two strata that need no IFEval install
    items = [*trail_items(), *parts_items()]
    first = [reply(item["item_id"], full(item), completion_tokens=300) for item in items]
    second = [reply(item["item_id"], full(item), completion_tokens=200) for item in items]
    for index in range(3):
        second[index] = reply(items[index]["item_id"], str(items[index]["expected"]["final"]))
    second[3] = reply(items[3]["item_id"], full(items[3]), finish="length")
    second[4] = reply(items[4]["item_id"], "Here you go:\n" + full(items[4]))
    report = readout(items, first, second)
    assert report["problems"] == [] and report["all"]["requests"] == 24 and report["all"]["pairs"] == 24
    assert report["all"]["first"]["met"] == 24 and report["all"]["second"]["met"] == 19
    assert report["all"]["second"]["by_status"] == {
        "met": 19,
        "format": 1,
        "omission": 3,
        "cut_off": 1,
        "malformed": 0,
        "error": 0,
    }
    assert report["all"]["second"]["covered"] == 20, "a reply with a preamble still shows everything asked"
    assert report["all"]["met_difference"]["difference"] == pytest.approx(-5 / 24)
    assert report["all"]["covered_difference"]["difference"] == pytest.approx(-4 / 24)
    assert (report["all"]["only_first_met"], report["all"]["only_second_met"]) == (5, 0)
    assert report["trail"]["pairs"] == 12 and report["parts"]["met_difference"]["difference"] == 0
    assert report["verdict"] == "harm flagged" and readout(items, first, first)["verdict"] == "no loss seen"

    missing = readout(items, first, second[:-1])
    assert missing["verdict"] is None and "holds 23 of 24" in missing["problems"][0]
    errored = readout(items, first, [reply(items[0]["item_id"], "", error="timeout"), *second[1:]])
    assert errored["verdict"] is None and any("failed requests" in problem for problem in errored["problems"])
    longer = readout(items, first, [reply(items[0]["item_id"], full(items[0]), prompt_tokens=51), *second[1:]])
    assert longer["verdict"] is None and any("different lengths" in problem for problem in longer["problems"])
    reseeded = readout(items, first, [reply(items[0]["item_id"], full(items[0]), seed=1), *second[1:]])
    assert reseeded["verdict"] is None and any("seed 0" in problem for problem in reseeded["problems"])
    with pytest.raises(ValueError, match="two replies"):
        grade(items, [first[0], first[0]])
    with pytest.raises(ValueError, match="does not hold"):
        grade(items, [reply("detail-trail-unknown", "1")])


def test_no_verdict_is_read_off_a_short_or_edited_roster(tmp_path):
    items = [*trail_items(), *parts_items()]
    replies = [reply(item["item_id"], full(item)) for item in items]
    whole = [*items, *ifeval_items(IFEVAL_ROWS)]
    assert any("holds 24 of 44" in problem for problem in readout(items, replies, replies)["problems"])
    assert problems(whole, {}, {})[0] == "the first collection holds 0 of 44 requests"
    path = tmp_path / "roster.jsonl"
    path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in items))
    with pytest.raises(ValueError, match="not the panel's roster"):
        load_roster(str(path))
