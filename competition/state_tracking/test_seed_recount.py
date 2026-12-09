"""The recount of SEED-STABILITY-1: its roster, its grade of one reply, its interval and the three conditions of
the registered rule."""

import json

import pytest

from . import budgets, readout
from .seed_recount import ARMS, BUDGET, DRAWS, SEEDS, STUDY, arm, interval, recount, roster, score


def reply(item: dict, tokens: int, right: bool = True, **changed) -> dict:
    """A reply to ``item`` as the collector writes it: the item's number when ``right``, another number if not."""
    text = item["expected"] if right else str(int(item["expected"]) + 1)
    base = {"item_id": item["item_id"], "seed": 0, "error": None, "finish_reason": "stop", "malformed": None}
    return base | {"response": text, "reasoning": "steps", "completion_tokens": tokens} | changed


def collection(items: list[dict], tokens: dict[str, int], wrong: dict[str, int] | None = None) -> dict:
    """Four arms on ``items``: each writes ``tokens`` of its own a reply and is wrong on its first ``wrong``
    questions."""
    wrong = wrong or {}
    return {
        name: [reply(item, tokens[name], right=n >= wrong.get(name, 0)) for n, item in enumerate(items)]
        for name in ARMS
    }


TOKENS = {"release": 400, "seed0": 200, "seed2": 240, "seed3": 320}


def test_the_roster_is_the_committed_inputs_with_their_answers():
    items = roster()
    assert len(items) == 36 and len({item["set_id"] for item in items}) == 6
    assert all(item["item_id"].startswith("ss1-dev-bins-") and item["expected"].isdigit() for item in items)


def test_a_reply_is_right_only_as_plain_text_that_ended_normally():
    item = roster()[0]
    assert score(item, reply(item, 192)) == {"right": True, "tokens": 192, "cut_off": False, "credit": 0.75}
    assert score(item, reply(item, 900))["credit"] == 0.0 and score(item, reply(item, 900))["right"]
    for changed in (
        {"finish_reason": "length", "completion_tokens": BUDGET},
        {"malformed": "the turn did not end"},
        {"tool_calls": [{"name": "calculator", "text": "{}"}]},
        {"error": "failed"},
        {"response": None},
        {"response": f"The answer is {item['expected']}"},
    ):
        graded = score(item, reply(item, 192, **changed))
        assert (graded["right"], graded["credit"]) == (False, 0.0), changed
    assert score(item, reply(item, 192, right=False))["right"] is False
    assert score(item, reply(item, 192, finish_reason="length"))["cut_off"]


def test_the_grade_and_the_interval_agree_with_the_eval_command():
    items = roster()
    assert budgets.CAPS[-1] == BUDGET and readout.DRAWS == DRAWS
    for n, item in enumerate(items):
        for answer in (
            reply(item, 100 + 20 * n),
            reply(item, 300, right=False),
            reply(item, 768, finish_reason="length"),
        ):
            assert score(item, answer)["credit"] == budgets.credit(item, answer)
            assert score(item, answer)["right"] == readout.is_right(item, answer)
    by_set = {f"set-{s}": [0.01 * (s + 1) * (q - 2) for q in range(6)] for s in range(6)}
    assert interval(by_set) == readout.interval_over_sets(by_set)
    low, high = interval(by_set)
    assert low < high


def test_an_arm_needs_every_question_once_in_order():
    items = roster()
    replies = [reply(item, 200) for item in items]
    assert len(arm(items, replies)) == 36
    for broken in (replies[:-1], replies[::-1], replies + replies[:1], [replies[0] | {"seed": 1}, *replies[1:]]):
        with pytest.raises(ValueError, match="one reply at seed 0"):
            arm(items, broken)
    with pytest.raises(ValueError, match="four registered arms"):
        recount(items, dict.fromkeys(SEEDS, replies))


def test_three_seeds_that_save_tokens_and_keep_their_answers_are_consistent():
    items = roster()
    report = recount(items, collection(items, TOKENS, wrong={"release": 2, "seed3": 3}))
    assert (report["questions"], report["sets"], report["right_in_all_four"]) == (36, 6, 33)
    assert report["arms"]["release"] == {
        "right": 34,
        "cut_off": 0,
        "mean_tokens": 400,
        "mean_credit": pytest.approx(34 / 36 * (1 - 400 / 768)),
    }
    seed3 = report["seeds"]["seed3"]
    assert (seed3["net_fewer_right"], seed3["failed_conditions"]) == (1, [])
    assert (seed3["gains"], seed3["losses"]) == ([], [items[2]["item_id"]])
    assert seed3["token_saving"] == pytest.approx(0.2) and seed3["token_saving_all_four_right"] == pytest.approx(0.2)
    assert list(seed3["token_saving_by_set"].values()) == [pytest.approx(0.2)] * 6
    seed0 = report["seeds"]["seed0"]
    assert (seed0["gains"], seed0["losses"]) == ([item["item_id"] for item in items[:2]], [])
    assert seed0["credit_change"] == pytest.approx((36 * (1 - 200 / 768) - 34 * (1 - 400 / 768)) / 36)
    low, high = seed0["credit_change_interval"]
    assert low <= seed0["credit_change"] <= high
    assert report["consistent_on_this_sample"]


@pytest.mark.parametrize(
    ("tokens", "wrong", "reason"),
    [
        ({"seed3": 321}, {}, "saves under 20% of generated tokens overall"),
        ({}, {"seed3": 2}, "more than one fewer right answer than the release"),
        ({}, {"release": 36}, "no question is right in all four arms"),
    ],
)
def test_each_missed_condition_is_named_and_ends_the_verdict(tokens, wrong, reason):
    items = roster()
    report = recount(items, collection(items, TOKENS | tokens, wrong=wrong))
    assert reason in report["seeds"]["seed3"]["failed_conditions"]
    assert not report["consistent_on_this_sample"]


def test_longer_replies_on_the_shared_right_answers_miss_the_rule_even_with_a_saving_overall():
    items = roster()
    replies = collection(items, TOKENS)
    replies["release"][0] = reply(items[0], BUDGET, right=False, finish_reason="length")
    replies["release"][1:] = [reply(item, 300) for item in items[1:]]
    replies["seed3"][0] = reply(items[0], 10)
    replies["seed3"][1:] = [reply(item, 310) for item in items[1:]]
    replies["release"][1:7] = [reply(item, 700) for item in items[1:7]]
    replies["seed3"][1:7] = [reply(item, 20, right=False) for item in items[1:7]]
    seed3 = recount(items, replies)["seeds"]["seed3"]
    assert seed3["token_saving"] > 0.2 and seed3["token_saving_all_four_right"] < 0
    assert "no fewer tokens on the questions right in all four arms" in seed3["failed_conditions"]


def test_the_committed_recount_is_the_raw_replies_and_agrees_with_the_registered_readout():
    replies = {name: readout.load(STUDY / "raw" / job / f"{name}.jsonl") for name, job in ARMS.items()}
    mine = json.loads((STUDY / "independent_recount.json").read_text())
    assert recount(roster(), replies) == {key: value for key, value in mine.items() if key != "replies_sha256"}
    registered = json.loads((STUDY / "readout.json").read_text())
    assert mine["consistent_on_this_sample"] is registered["consistent_on_sample"] is True
    assert mine["right_in_all_four"] == registered["common_successes"] == 36
    for name in ARMS:
        ours, theirs = mine["arms"][name], registered["arms"][name]
        assert (ours["right"], ours["cut_off"]) == (theirs["correct"], theirs["cutoffs"])
        assert (ours["mean_tokens"], ours["mean_credit"]) == (theirs["mean_tokens"], theirs["mean_credit"])
    for name in SEEDS:
        ours, theirs = mine["seeds"][name], registered["vs_release"][name]
        assert (len(ours["gains"]), len(ours["losses"])) == (theirs["gains"], theirs["losses"])
        assert ours["token_saving"] == pytest.approx(theirs["fraction_saved"], abs=1e-12)
        assert ours["credit_change"] == theirs["credit_change"]
        assert ours["credit_change_interval"] == theirs["credit_interval"]
        assert ours["failed_conditions"] == theirs["failed_conditions"] == []
