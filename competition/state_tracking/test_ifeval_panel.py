"""The IFEval panel: which prompts it asks, how a reply is graded and when two models get a verdict."""

import pytest

from . import ifeval_panel
from .detail_panel import LANGDETECT_SEED, ifeval_items
from .ifeval_panel import PILOT, PROMPTS, build_items, family, grade, grade_one, pilot_items, problems, readout

KINDS = ("keywords:existence", "punctuation:no_comma", "change_case:english_lowercase")


def ifeval_row(key: int) -> dict:
    """A prompt with one length instruction and one of KINDS, which the fake checker below can read."""
    names = ["length_constraints:number_words", KINDS[key % len(KINDS)]]
    kwargs = [{"num_words": 3, "relation": "at least", "unused": None}, {}]
    return {"key": key, "prompt": f"Write about topic {key}.", "instruction_id_list": names, "kwargs": kwargs}


ROWS = [ifeval_row(key) for key in range(150)]


def reply(item_id: str, text: str | None, finish: str = "stop", error: str | None = None, **fields) -> dict:
    row = {"item_id": item_id, "response": text, "finish_reason": finish, "error": error, "malformed": None}
    return {**row, "seed": 0, "completion_tokens": 100, "prompt_tokens": 50, **fields}


@pytest.fixture
def fake_checkers(monkeypatch):
    """Stand in for IFEval's checkers: a length instruction is followed by three words or more, and any other
    by a reply that does not say "skip"."""

    def follows(expected: dict, text: str) -> list[bool]:
        long_enough, kept = len(text.split()) >= 3, "skip" not in text
        return [long_enough if name.startswith("length") else kept for name in expected["instruction_id_list"]]

    monkeypatch.setattr(ifeval_panel, "follows", follows)


def test_the_panel_is_eighty_prompts_by_hash_that_the_detail_panel_did_not_ask():
    items = build_items(ROWS)
    asked_before = {item["item_id"].removeprefix("detail-ifeval-") for item in ifeval_items(ROWS)}
    keys = [item["item_id"].removeprefix("ifeval-") for item in items]
    assert len(items) == PROMPTS == 80 and len(set(keys)) == PROMPTS and len(asked_before) == 20
    assert not asked_before & set(keys)
    assert items == build_items(ROWS[::-1]), "the panel does not depend on the order of the IFEval file"
    assert keys != sorted(keys, key=int), "the order is a hash and not the file's"
    first = items[0]
    assert [message["role"] for message in first["messages"]] == ["system", "user"]
    assert first["messages"][1]["content"] == first["expected"]["prompt"]
    assert first["expected"]["kwargs"][0] == {"num_words": 3, "relation": "at least"}
    with pytest.raises(ValueError, match="fewer than"):
        build_items(ROWS[: 20 + PROMPTS + PILOT - 1])


def test_the_pilot_prompts_are_the_next_twenty_and_none_is_in_the_panel():
    panel = {item["messages"][1]["content"] for item in build_items(ROWS)}
    pilot = pilot_items(ROWS)
    assert len(pilot) == PILOT == 20 and all(item["item_id"].startswith("ifeval-pilot-") for item in pilot)
    assert not panel & {item["messages"][1]["content"] for item in pilot}
    asked_before = {item["messages"][1]["content"] for item in ifeval_items(ROWS)}
    assert not asked_before & {item["messages"][1]["content"] for item in pilot}


def test_a_reply_is_met_only_when_it_ended_normally_and_follows_every_instruction(fake_checkers):
    item = build_items(ROWS)[0]
    met = grade_one(item, reply(item["item_id"], "three plain words"))
    assert (met["status"], met["met"], met["followed"], met["visible_words"]) == ("met", True, [True, True], 3)
    short = grade_one(item, reply(item["item_id"], "two words"))
    assert (short["status"], short["met"], short["followed"]) == ("missed", False, [False, True])
    assert grade_one(item, reply(item["item_id"], "please skip this one"))["followed"] == [True, False]
    cut = grade_one(item, reply(item["item_id"], "three plain words", finish="length"))
    assert (cut["status"], cut["met"], cut["followed"]) == ("cut_off", False, None)
    for broken in (
        reply(item["item_id"], None),
        reply(item["item_id"], "three plain words", malformed="no end of turn"),
        reply(item["item_id"], "three plain words", finish="tool_calls"),
    ):
        assert grade_one(item, broken)["status"] == "malformed" and grade_one(item, broken)["met"] is False
    failed = grade_one(item, reply(item["item_id"], None, error="timeout"))
    assert (failed["status"], failed["met"]) == ("error", None)
    assert family("length_constraints:number_words") == "length_constraints"


def test_grading_refuses_an_unknown_prompt_and_a_second_reply(fake_checkers):
    items = build_items(ROWS)
    one = reply(items[0]["item_id"], "three plain words")
    assert set(grade(items, [one])) == {items[0]["item_id"]}
    with pytest.raises(ValueError, match="two replies"):
        grade(items, [one, one])
    with pytest.raises(ValueError, match="does not hold"):
        grade(items, [reply("ifeval-9999", "three plain words")])


def collections(items: list[dict], second_missed: int, second_gained: int = 0) -> tuple[list[dict], list[dict]]:
    """Two full collections: the first misses its first ``second_gained`` prompts, the second the next
    ``second_missed``."""
    first = [
        reply(item["item_id"], "two words" if n < second_gained else "three plain words")
        for n, item in enumerate(items)
    ]
    lost = range(second_gained, second_gained + second_missed)
    second = [
        reply(item["item_id"], "please skip this one" if n in lost else "three plain words")
        for n, item in enumerate(items)
    ]
    return first, second


@pytest.mark.parametrize(
    ("lost", "reading"),
    [(0, "no loss seen"), (3, "no loss seen"), (4, "inconclusive"), (7, "inconclusive"), (8, "harm flagged")],
)
def test_the_verdict_is_the_math_checks_rule_on_the_share_of_prompts_met(fake_checkers, lost, reading):
    items = build_items(ROWS)
    report = readout(items, *collections(items, lost))
    assert report["problems"] == [] and report["verdict"] == reading
    assert report["met_difference"]["difference"] == pytest.approx(-lost / PROMPTS)
    assert (report["first"]["met"], report["second"]["met"]) == (PROMPTS, PROMPTS - lost)
    assert len(report["only_first_met"]) == lost and report["only_second_met"] == []


def test_the_readout_counts_statuses_instructions_and_families(fake_checkers):
    items = build_items(ROWS)
    first, second = collections(items, second_missed=2, second_gained=1)
    second[5] = reply(items[5]["item_id"], "three plain words", finish="length")
    report = readout(items, first, second)
    assert report["first"]["by_status"] == {"met": 79, "missed": 1, "cut_off": 0, "malformed": 0, "error": 0}
    assert report["second"]["by_status"] == {"met": 77, "missed": 2, "cut_off": 1, "malformed": 0, "error": 0}
    assert (report["first"]["instructions_asked"], report["first"]["instructions_followed"]) == (160, 159)
    assert report["second"]["instructions_followed"] == 160 - 2 - 2, "a cut-off reply follows neither instruction"
    assert report["first"]["by_family"]["length_constraints"] == {"followed": 79, "asked": 80}
    assert sum(entry["asked"] for entry in report["second"]["by_family"].values()) == 160
    assert report["only_second_met"] == [items[0]["item_id"]] and len(report["only_first_met"]) == 3
    assert report["first"]["mean_visible_words"] == pytest.approx((79 * 3 + 2) / 80)
    assert report["met_difference"]["difference"] == pytest.approx(-2 / 80) and report["verdict"] == "no loss seen"


def test_no_verdict_without_two_complete_matched_collections(fake_checkers):
    items = build_items(ROWS)
    first, second = collections(items, 0)
    assert readout(items, first, second[:-1])["verdict"] is None
    assert "the second collection holds 79 of 80 prompts" in readout(items, first, second[:-1])["problems"]
    failed = [*second[:-1], reply(items[-1]["item_id"], None, error="timeout")]
    assert readout(items, first, failed)["problems"] == ["the second collection has failed requests"]
    other_seed = [*second[:-1], second[-1] | {"seed": 1}]
    assert readout(items, first, other_seed)["problems"] == ["the second collection is not all at seed 0"]
    longer = [*second[:-1], second[-1] | {"prompt_tokens": 51}]
    assert readout(items, first, longer)["problems"] == ["a prompt has different lengths in the two collections"]
    graded = grade(items[:10], first[:10])
    assert problems(items[:10], graded, graded) == ["the roster holds 10 of 80 prompts"]


def test_no_verdict_is_read_off_another_roster(tmp_path):
    path = tmp_path / "roster.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="not the panel's roster"):
        ifeval_panel.load_roster(str(path))


def test_the_language_checks_give_one_verdict_on_every_run():
    detector = pytest.importorskip("langdetect")
    pytest.importorskip("instruction_following_eval")
    detector.DetectorFactory.seed = None
    item = {
        "item_id": "ifeval-0",
        "expected": {
            "prompt": "Reply in lowercase English.",
            "instruction_id_list": ["change_case:english_lowercase", "language:response_language"],
            "kwargs": [{}, {"language": "en"}],
        },
    }
    ambiguous = {"item_id": "ifeval-0", "response": "please continue", "finish_reason": "stop", "error": None}
    verdicts = {tuple(grade_one(item, ambiguous)["followed"]) for _ in range(40)}
    assert detector.DetectorFactory.seed == LANGDETECT_SEED == 0
    assert len(verdicts) == 1, "an unseeded detector reads this text two ways"
