"""Synthetic tests of the paired weight-edit screen."""

import pytest

from .generator import DEPTHS, LENGTH
from .weight_readout import compare


def fixture():
    items = [
        {"item_id": f"we1-{n}-{d}", "set_id": f"we1-{n}", "length": LENGTH, "depth": d, "expected": str(d)}
        for n in range(6)
        for d in DEPTHS
    ]
    arms = {
        arm: [
            {
                "item_id": item["item_id"],
                "seed": 0,
                "response": item["expected"],
                "finish_reason": "stop",
                "error": None,
                "reasoning": None,
                "seconds": 1,
                "completion_tokens": tokens,
                "prompt_tokens": 200,
            }
            for item in items
        ]
        for arm, tokens in {"original": 220, "late": 140, "matched": 180, "half": 260, "strong": 160}.items()
    }
    return items, arms


def test_alignment_cutoffs_and_common_savings():
    items, arms = fixture()
    arms["original"][0].update(finish_reason="length", completion_tokens=768)
    arms["late"][1].update(response="wrong")
    arms["half"][2].update(response=None, malformed=True)
    arms["late"].reverse()
    result = compare(items, arms, seeds=[0])
    assert result["screen_met"]
    assert result["common_correct"] == 33
    assert result["arms"]["original"]["cutoffs"] == 1
    diff = result["differences"]["late_minus_original"]
    assert diff["gains"] == diff["losses"] == 1
    assert diff["both_correct"] == 34
    assert diff["credit"]["difference"] == pytest.approx(35 * 80 / (36 * 768))
    assert diff["token_savings_both_correct"] == pytest.approx(1 - 140 / 220)
    assert diff["token_savings"] == pytest.approx(1 - 140 * 36 / (220 * 35 + 768))


def test_bootstrap_keeps_each_set_together_and_all_gates_matter():
    items, arms = fixture()
    for row in arms["late"][:6]:
        row["completion_tokens"] = 260
    result = compare(items, arms, seeds=[0])
    assert result["differences"]["late_minus_original"]["credit"]["interval"] == pytest.approx([20 / 768, 80 / 768])
    assert not result["screen_checks"]["beats_all_uniform_controls"]  # tie with strong
    assert not result["screen_met"]
    arms["late"][0]["response"] = "wrong"
    assert not compare(items, arms, seeds=[0])["screen_checks"]["no_net_accuracy_loss"]
    for row in arms["original"]:
        row["completion_tokens"] = 161
    assert not compare(items, arms, seeds=[0])["screen_checks"]["credit_gain_at_least_0.02"]


def test_no_common_answer():
    items, arms = fixture()
    for row in arms["late"]:
        row.update(response=None, malformed=True)
    result = compare(items, arms, seeds=[0])
    assert not result["screen_met"]
    assert result["arms"]["late"]["mean_tokens_common_correct"] is None
    assert result["differences"]["late_minus_half"]["token_savings_both_correct"] is None


@pytest.mark.parametrize(
    "change",
    [
        lambda i, a: a.pop("half"),
        lambda i, a: a["matched"].pop(),
        lambda i, a: a["late"].append(a["late"][0]),
        lambda i, a: a["strong"][0].update(error="timeout"),
        lambda i, a: a["late"][0].update(seed=False),
        lambda i, a: a["half"][0].update(prompt_tokens=201),
        lambda i, a: a["late"][0].update(attempts=2),
        lambda i, a: a["original"][0].update(finish_reason="length"),
        lambda i, a: i[0].update(item_id=i[1]["item_id"]),
        lambda i, a: i[0].update(depth=i[1]["depth"]),
        lambda i, a: i.pop(),
    ],
)
def test_reject_incomplete_or_mismatched_data(change):
    items, arms = fixture()
    change(items, arms)
    with pytest.raises(ValueError):
        compare(items, arms, seeds=[0])
