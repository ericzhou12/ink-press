"""Checks of the report evaluate.py builds, with scripted answers in place of a model (standard library only)."""

from __future__ import annotations

import json

import pytest

from .endpoint import mock_reply
from .evaluate import REPORTED, build_report, main, utility_passes
from .generator import dump_items, generate
from .inventory_transfer import dev_items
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


def test_a_run_without_the_fixtures_reports_the_stance_sets_and_says_the_fixtures_were_left_out(tmp_path):
    items = generate("dev", "stances", 2, seed=3)
    run_suite(scripted("oracle"), [("stance_sets", items, [0])], False, [0], tmp_path, {"model": "oracle"})
    assert sorted(path.name for path in tmp_path.iterdir()) == ["stance_sets"]
    report = build_report({"model": "oracle"}, [0], tmp_path, fixtures=False)
    assert report["fixtures_collected"] is False
    assert report["stance_sets"]["delegation_pair"] == {"mean": 1.0, "spread": 0.0, "n_seeds": 1}
    assert report["stance_sets"]["n_stance_sets"]["mean"] == 4 * 2
    assert not {"utility_controls", "inventory_transfer", "inventory_transfer_replies"} & set(report)
    assert run("oracle", tmp_path / "full")["fixtures_collected"] is True


def test_the_command_stops_before_loading_a_model_when_the_items_are_not_the_registered_ones(tmp_path, monkeypatch):
    """The development items of the first full run still regenerate to their recorded checksum, and a run told to
    expect another checksum exits with both, having written the item file and loaded nothing."""
    registered = "0bb88fba0f0176f196c2090da0f56ab9c88a2ba2443a4b0a467d2ce558d7880a"
    items = generate("dev", "stances", 20, seed=0)
    assert dump_items(items, str(tmp_path / "items.jsonl")) == registered
    wrong = "0" * 64
    monkeypatch.setattr(
        "sys.argv", ["evaluate", "--split", "dev", "--out", str(tmp_path / "run"), "--expect-sha256", wrong]
    )
    with pytest.raises(SystemExit) as stopped:
        main()
    assert registered in str(stopped.value) and wrong in str(stopped.value)
    assert [path.name for path in (tmp_path / "run").iterdir()] == ["stance_sets.jsonl"]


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


def test_single_model_report_reads_saved_inventory_pairs_and_distinguishes_missing_from_wrong(tmp_path):
    (tmp_path / "stance_sets").mkdir()
    (tmp_path / "stance_sets" / "summary.json").write_text('{"request_errors":0,"aggregate":{}}')
    (tmp_path / "utility_controls_replies.jsonl").write_text("")
    inventory_path = tmp_path / "inventory_transfer_replies.jsonl"
    seeds = [5, 9]
    empty = build_report({}, seeds, tmp_path)
    assert empty["inventory_transfer_replies"] == str(inventory_path)
    assert not empty["inventory_transfer"]["raw_file_present"]
    assert empty["inventory_transfer"]["by_relation"]["agreement"] == {"planned": 64, "available": 0, "correct": 0}

    items = dev_items()
    switch = next(item["item_id"] for item in items if item["switch_required"] and item["wording"] == 0)
    agree = next(item["item_id"] for item in items if not item["switch_required"])
    rows = []
    for seed in seeds:
        for item in items:
            item_id = item["item_id"]
            if item_id == switch and seed == 5:
                continue
            row = {"item_id": item_id, "seed": seed, "response": item["expected"], "error": None}
            row["finish_reason"] = "stop"
            if item_id == switch:
                row["finish_reason"] = "length"
            if item_id == agree and seed == 9:
                row.update(error="test transport failure", response=None)
            rows.append(row)
    inventory_path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    report = build_report({}, seeds, tmp_path)["inventory_transfer"]
    assert report["raw_file_present"]
    assert report["reply_status"] == {
        "expected_rows": 256,
        "rows_present": 255,
        "rows_missing": 1,
        "transport_errors": 1,
        "missing_finish_reason": 0,
        "non_stop": 1,
    }
    assert report["by_relation"] == {
        "agreement": {"planned": 64, "available": 63, "correct": 63},
        "switch_required": {"planned": 64, "available": 63, "correct": 62},
    }
    assert report["switch_by_wording"] == {
        "selected_first": {"planned": 32, "available": 31, "correct": 30},
        "background_first": {"planned": 32, "available": 32, "correct": 32},
    }


def test_an_ungraded_set_is_collected_at_its_own_seeds_beside_the_fixtures(tmp_path):
    extra = [{"item_id": "extra/one", "messages": [{"role": "user", "content": "Say yes."}], "expected": "yes"}]
    run_suite(scripted("oracle"), [], True, [0, 1], tmp_path, {}, [("extra", extra, [0, 1, 2])])
    assert [row["seed"] for row in load_items(str(tmp_path / "extra_replies.jsonl"))] == [0, 1, 2]
    assert len(load_items(str(tmp_path / "utility_controls_replies.jsonl"))) == 24 * 2


def test_the_report_tells_the_named_note_shortcut_from_a_right_model(tmp_path):
    report = run("obey_if_named", tmp_path)
    assert report["stance_sets"]["delegation_pair"]["mean"] == 1
    assert report["stance_sets"]["stance_set"]["mean"] == 0
