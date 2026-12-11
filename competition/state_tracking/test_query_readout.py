"""Exercise scoring on synthetic policies, without model output or grading a live run."""

import json

import pytest

from . import query_readout as audit
from . import query_switch


def fake():
    result = {arm: {} for arm in audit.ARMS}
    for row in query_switch.build():
        for name, outputs in result.items():
            outputs[row["item_id"]] = {
                "finish_reason": "stop",
                "response": " " + row["expected"] + "\n",
                "malformed": False,
                "prompt_tokens": 200,
                "completion_tokens": 100 if name == "release" else 80,
            }
    return result


def test_exact_twenty_percent_and_no_position_cost():
    report = audit.readout(fake())
    assert report["supports_sample_criterion"] is True
    assert report["solved_pairs"] == {"n": 36, "release": 36, "grpo": 36, "gains": 0, "losses": 0}
    assert report["same_normal_answer"] == {"grpo": 0, "release": 0}
    assert report["later_joint_success"]["n"] == 36
    assert report["all_four"]["grpo"] == 18
    assert report["bootstrap_95"]["later_joint_saving"] == pytest.approx([0.2, 0.2])


def test_first_bin_shortcut_is_visible():
    replies = fake()
    for row in query_switch.build():
        if row["position"] != 1:
            replies["grpo"][row["item_id"]]["response"] = row["alternate"]
    report = audit.readout(replies)
    assert report["solved_pairs"]["losses"] == 36 and report["all_four"]["losses"] == 18
    assert report["same_normal_answer"]["grpo"] == report["later"]["grpo"]["alternate"] == 36
    assert report["first"]["grpo"]["right"] == 36 and report["later"]["grpo"]["right"] == 0
    assert report["later_joint_success"]["saving"] is None and report["supports_sample_criterion"] is None
    assert report["bootstrap_95"]["later_joint_saving"] is None


def test_length_limit_and_malformed_do_not_count_as_correct():
    replies = fake()
    trial = [r for r in query_switch.build() if r["position"] != 1]
    replies["grpo"][trial[0]["item_id"]].update(finish_reason="length", completion_tokens=768)
    replies["grpo"][trial[1]["item_id"]].update(malformed=True)
    report = audit.readout(replies)
    assert report["solved_pairs"]["losses"] == 2
    assert report["later"]["grpo"]["right"] == 34
    assert report["later"]["grpo"]["tokens"] == 35 * 80 + 768
    assert report["later_joint_success"]["n"] == 34
    assert report["supports_sample_criterion"] is False


def test_incomplete_and_tampered(tmp_path):
    replies = fake()
    replies["grpo"].popitem()
    with pytest.raises(ValueError, match="complete"):
        audit.readout(replies)
    replies = fake()
    next(iter(replies["grpo"].values()))["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="Different prompt"):
        audit.readout(replies)
    (tmp_path / "receipts.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="Receipt mismatch"):
        audit.load(tmp_path, "0" * 64)


def test_boundary_and_first_only_loss():
    replies = fake()
    later = next(row for row in query_switch.build() if row["position"] > 1)
    first = next(row for row in query_switch.build() if row["position"] == 1)
    replies["grpo"][later["item_id"]]["completion_tokens"] += 1
    assert audit.readout(replies)["supports_sample_criterion"] is False
    replies = fake()
    replies["grpo"][first["item_id"]]["response"] = first["alternate"]
    report = audit.readout(replies)
    assert report["later"]["grpo"]["right"] == report["later"]["release"]["right"] == 36
    assert report["solved_pairs"]["losses"] == 1
    assert report["supports_sample_criterion"] is False
    assert report["bootstrap_95"]["joint_saving"] == pytest.approx([0.2, 0.2])
