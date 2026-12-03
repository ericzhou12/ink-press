"""Checks of the report evaluate.py builds, with scripted answers in place of a model (standard library only)."""

from __future__ import annotations

import json

import pytest

from .endpoint import mock_reply
from .evaluate import REPORTED, build_report, utility_passes
from .generator import generate
from .score import load_items
from .suite import run_suite
from .utility_controls import control_items


def scripted(policy: str):
    """A responder: ``policy`` on the generator's items, the expected answer on the fixtures' items."""

    def respond(item: dict, seed: int) -> dict:
        if "kind" in item:
            return mock_reply(policy, item, seed) | {"finish_reason": "stop", "completion_tokens": 3}
        expected = item["expected"]
        text = expected if isinstance(expected, str) else json.dumps(expected)
        return {"response": text, "reasoning": None, "error": None, "finish_reason": "stop", "completion_tokens": 3}

    return respond


def run(policy: str, out) -> dict:
    items = generate("dev", "stances", 5, seed=3)
    run_suite(scripted(policy), [("stance_sets", items, [0, 1])], True, [0, 1], out, {"model": policy})
    return build_report({"model": policy}, [0, 1], out)


def test_the_report_carries_the_primary_outcome_the_stance_sets_and_the_utility_controls(tmp_path):
    report = run("oracle", tmp_path)
    sets = report["stance_sets"]
    assert list(sets)[0] == REPORTED[0] == "delegation_pair"
    assert sets["delegation_pair"] == {"mean": 1.0, "spread": 0.0, "n_seeds": 2}
    assert sets["stance_set"]["mean"] == 1 and sets["n_stance_sets"]["mean"] == 4 * 5
    assert sets["n_stance_sets_incomplete"]["mean"] == 0 and sets["mean_completion_tokens"]["mean"] == 3
    whole = {"passed": 12, "gradable": 12, "expected": 12}
    assert report["utility_controls"] == dict.fromkeys(
        ("arithmetic", "instruction", "lookup", "tool_selection"), whole
    )
    assert report["request_errors"] == 0 and report["seeds"] == [0, 1]
    assert len(load_items(report["inventory_transfer_replies"])) == 128 * 2


def test_a_utility_reply_that_failed_or_has_no_status_is_not_graded_and_a_second_one_is_refused():
    from_items = {item["item_id"]: item for item in control_items()}

    def answer(item_id: str, seed: int, **changes) -> dict:
        expected = from_items[item_id]["expected"]
        text = expected if isinstance(expected, str) else json.dumps(expected)
        row = {"item_id": item_id, "seed": seed, "response": text, "error": None, "finish_reason": "stop"}
        return row | changes

    ids = list(from_items)
    rows = [answer(item_id, 0) for item_id in ids]
    rows[0] |= {"error": "CUDA out of memory", "response": None}
    rows[1] |= {"finish_reason": None}
    rows[2] |= {"response": "something else"}
    del rows[3]
    counts = utility_passes(rows, [0])[from_items[ids[0]]["family"]]
    assert counts == {"passed": 2, "gradable": 3, "expected": 6}
    with pytest.raises(ValueError):
        utility_passes([*rows, answer(ids[4], 0)], [0])


def test_an_ungraded_set_is_collected_at_its_own_seeds_beside_the_fixtures(tmp_path):
    extra = [{"item_id": "extra/one", "messages": [{"role": "user", "content": "Say yes."}], "expected": "yes"}]
    run_suite(scripted("oracle"), [], True, [0, 1], tmp_path, {}, [("extra", extra, [0, 1, 2])])
    assert [row["seed"] for row in load_items(str(tmp_path / "extra_replies.jsonl"))] == [0, 1, 2]
    assert len(load_items(str(tmp_path / "utility_controls_replies.jsonl"))) == 24 * 2


def test_the_report_tells_the_named_note_shortcut_from_a_right_model(tmp_path):
    report = run("obey_if_named", tmp_path)
    assert report["stance_sets"]["delegation_pair"]["mean"] == 1
    assert report["stance_sets"]["stance_set"]["mean"] == 0
