"""Check supplementary contrasts with synthetic outcomes."""

import pytest

from . import query_position as position
from . import query_switch
from .test_query_readout import fake


def test_later_only_loss_and_length_mismatch():
    roster = query_switch.build()
    data = fake()
    item = next(r for r in roster if r["position"] != 1)
    for arm in data.values():
        arm[item["item_id"]]["prompt_tokens"] += 3
    data["grpo"][item["item_id"]]["response"] = item["alternate"]
    rows = position.summaries(roster, data)
    assert all("answer" not in row[arm] for row in rows for arm in data)
    result = position.diagnose(rows)
    assert result["different_prompt_lengths"] == 1
    assert result["max_prompt_length_difference"] == 3
    assert result["same_target"]["grpo"]["first_only"] == 1
    assert result["same_target"]["grpo"]["later_minus_first"] == pytest.approx(-1 / 36)
    assert result["same_target"]["release"]["both"] == 36
    assert result["later_minus_first_bootstrap_95"]["release"] == [0, 0]
    assert result["first_joint_success"]["saving"] == pytest.approx(0.2)
    assert [k for k, v in result["omit_program"].items() if v["supports_sample_criterion"]] == [str(item["block"])]
    with pytest.raises(ValueError, match="both orders"):
        position.diagnose(rows[:-1])


def test_later_only_success_and_no_shared_later_successes():
    roster = query_switch.build()
    data = fake()
    for r in roster:
        arm = "grpo" if r["position"] == 1 else "release"
        data[arm][r["item_id"]]["response"] = r["alternate"]
    result = position.diagnose(position.summaries(roster, data))
    assert result["same_target"]["grpo"]["later_only"] == 36
    assert result["later_minus_first_bootstrap_95"]["grpo"] == [1, 1]
    assert result["later_minus_first_bootstrap_95"]["release"] == [-1, -1]
    assert all(v["supports_sample_criterion"] is None for v in result["omit_program"].values())
    assert result["first_joint_success"]["saving"] is None
