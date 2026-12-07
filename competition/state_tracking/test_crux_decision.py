"""Synthetic checks of the precommitted CRUX-O-2 rule. No actual answers or model calls."""

import hashlib
import json

import pytest

from . import crux_decision as runner
from .crux_decision import ARMS, SIZE, decision, evaluate, read_replies, roster
from .crux_score import score


def fake(tokens, wrong=0):
    return [
        {
            "item_id": str(i),
            "seed": 0,
            "response": str(int(i >= wrong)),
            "finish_reason": "stop",
            "completion_tokens": tokens,
            "prompt_tokens": 50,
        }
        for i in range(SIZE)
    ]


def compare(replies):
    keys = [{"item_id": str(i), "expected": "1"} for i in range(SIZE)]
    return evaluate(keys, replies)["registered_checks"]


def test_thresholds_are_inclusive_except_credit_and_use_all_answers():
    result = compare({"release": fake(600), "grpo": fake(480, wrong=2)})
    assert set(result) == {"grpo_vs_release"}
    primary = result["grpo_vs_release"]
    assert primary["generated_token_reduction"] == 0.2
    assert primary["criteria_met"] and primary["correct_difference"] == -2
    other = compare({"release": fake(599), "grpo": fake(480, wrong=2)})["grpo_vs_release"]
    assert not other["criteria_met"] and not other["at_least_twenty_percent_fewer_tokens"]
    assert other["positive_credit_lower_bound"]


def test_zero_credit_lower_endpoint_fails_even_with_roundoff():
    pair = {
        "both_graded": SIZE,
        "first": {"generated_tokens": 600, "correct": 0},
        "second": {"generated_tokens": 300, "correct": 0},
        "credit": {"interval": [1e-18, 1e-18]},
    }
    result = decision(pair, {str(i): 0 for i in range(SIZE)})
    assert result["credit_interval"] == [0, 0]
    assert not result["positive_credit_lower_bound"] and not result["criteria_met"]


def test_three_lost_answers_fail_and_missing_comparison_stays_unscored():
    result = compare({"release": fake(600), "grpo": fake(200, wrong=3)})
    assert not result["grpo_vs_release"]["at_most_two_fewer_correct"]
    assert not result["grpo_vs_release"]["criteria_met"]
    partial = compare({"release": fake(600), "grpo": fake(200)[:-1]})
    assert partial["grpo_vs_release"] == {"complete": False, "criteria_met": None}


def test_failed_request_is_not_a_completed_pair():
    baseline = fake(600)
    baseline[-1]["error"] = "transport"
    result = compare({"release": baseline, "grpo": fake(200)})
    assert result["grpo_vs_release"]["criteria_met"] is None


@pytest.mark.parametrize("change", [{"attempts": 2}, {"attempts": True}, {"prompt_tokens": 49}])
def test_inconsistent_collection_rejected(change):
    replies = {arm: fake(100)[:1] for arm in ARMS}
    replies["grpo"][0].update(change)
    with pytest.raises(ValueError, match="retry|prompt"):
        compare(replies)


def test_no_other_key_or_reused_file_or_modified_input(tmp_path):
    files = {arm: arm + ".jsonl" for arm in ARMS}
    hashes = {}
    for name in files.values():
        data = (json.dumps({"label": name}) + "\n").encode()
        (tmp_path / name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sha256": hashes}))
    assert read_replies(manifest, files)["release"] == [{"label": "release.jsonl"}]
    with pytest.raises(ValueError, match="distinct"):
        read_replies(manifest, files | {"grpo": files["release"]})
    with pytest.raises(ValueError, match="Checksum"):
        roster(tmp_path / files["release"])
    (tmp_path / files["grpo"]).write_text("bad input")
    with pytest.raises(ValueError, match="Checksum"):
        read_replies(manifest, files)


def test_amendment_rejects_missing_or_extra_arms():
    for replies in ({"release": []}, {"release": [], "grpo": [], "sft": []}):
        with pytest.raises(ValueError, match="only release and GRPO"):
            compare(replies)


def test_cli_two_arms_matches_original_scorer(tmp_path, monkeypatch, capsys):
    replies = {"release": fake(600), "grpo": fake(480)}
    keys = [{"item_id": str(i), "expected": "1"} for i in range(SIZE)]
    manifest = tmp_path / "manifest.json"
    hashes = {}
    args = ["crux_decision", "--key", "fixture", "--manifest", str(manifest)]
    for arm, rows in replies.items():
        name = f"{arm}/replies.jsonl"
        path = tmp_path / name
        path.parent.mkdir()
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        args.extend([f"--{arm}", name])
    manifest.write_text(json.dumps({"sha256": hashes}))
    monkeypatch.setattr(runner, "roster", lambda path: keys)
    monkeypatch.setattr(runner.sys, "argv", args)
    runner.main()
    report = json.loads(capsys.readouterr().out)
    assert report["readout"] == score(keys, replies)
    assert report["registered_checks"]["grpo_vs_release"]["criteria_met"]
    assert report["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert set(report["raw_files"]) == {"release", "grpo"}
    with pytest.raises(ValueError, match="relative"):
        read_replies(manifest, report["raw_files"] | {"grpo": str(tmp_path / "grpo/replies.jsonl")})
