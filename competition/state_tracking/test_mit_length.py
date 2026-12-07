"""Check the length-transfer questions, input projection and paired accounting without model calls."""

import hashlib
import json

import pytest

from . import mit_length as ml


def replies(tokens):
    return [
        {
            "item_id": r["item_id"],
            "seed": 0,
            "completion_tokens": tokens,
            "prompt_tokens": 512,
            "error": None,
            "seconds": 1,
            "reasoning": None,
            "response": r["expected"],
            "finish_reason": "stop",
            "malformed": None,
        }
        for r in ml.items()
    ]


def test_only_messages_and_ids_leave_the_local_roster():
    roster = ml.items()
    data = ml.inputs()
    assert hashlib.sha256(data).hexdigest() == ml.INPUTS_SHA
    assert len(roster) == 18 and len({r["set_id"] for r in roster}) == 3
    assert all(r["item_id"].startswith("ml1-") and r["set_id"].startswith("ml1-") for r in roster)
    assert [json.loads(line) for line in data.splitlines()] == [
        {"item_id": row["item_id"], "messages": row["messages"]} for row in roster
    ]


@pytest.mark.parametrize("field", ["messages", "program"])
def test_reject_duplicate_text_or_program_even_with_new_ids(field):
    rows = ml.items()
    rows[1][field] = rows[0][field]
    if field == "program":
        rows[1]["query"] = rows[0]["query"]
    else:
        rows[1]["messages"][1]["content"] += " "
    with pytest.raises(ValueError, match="Repeated"):
        ml._check_overlap(rows)


def test_wrong_cutoffs_malformed_turns_and_paired_savings():
    release, adapter = replies(800), replies(400)
    release[0].update(finish_reason="length", completion_tokens=1536)
    adapter[1].update(malformed="failed to parse")
    adapter[2].update(response="answer " + adapter[2]["response"])
    adapter[3].update(finish_reason="length", completion_tokens=1536)
    adapter.reverse()
    result = ml.compare(release, adapter)
    pooled = result["pooled"]
    assert pooled["pairs"] == 18 and pooled["both_correct"] == 14
    assert pooled["gains"] == 1 and pooled["losses"] == 3 and pooled["both_wrong"] == 0
    assert pooled["new_cutoffs"] == pooled["removed_cutoffs"] == 1
    assert pooled["adapter"]["malformed"] == 1
    assert pooled["adapter"]["mean_credit"] == pytest.approx(15 * (1536 - 400) / (18 * 1536))
    assert pooled["release"]["mean_credit"] == pytest.approx(17 * (1536 - 800) / (18 * 1536))
    assert pooled["token_savings_both_correct"] == 0.5
    assert pooled["token_savings"] == pytest.approx(1 - (400 * 17 + 1536) / (800 * 17 + 1536))
    assert [row["pairs"] for row in result["by_depth"].values()] == [3] * 6
    assert result["by_depth"]["2"]["gains"] == 1


def test_undefined_common_savings():
    adapter = replies(400)
    for row in adapter:
        row["response"] = None
    result = ml.compare(replies(800), adapter)["pooled"]
    assert result["token_savings_both_correct"] is None
    assert result["adapter"]["mean_credit"] == 0


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.pop(),
        lambda rows: rows.append(rows[0]),
        lambda rows: rows[0].update(seed=False),
        lambda rows: rows[0].update(error="failed"),
        lambda rows: rows[0].update(item_id="unknown"),
        lambda rows: rows[0].update(finish_reason="length"),
        lambda rows: rows[0].update(completion_tokens=1537),
        lambda rows: rows[0].update(prompt_tokens=513),
        lambda rows: rows[0].update(attempts=2),
        lambda rows: rows[0].update(seconds=float("nan")),
    ],
)
def test_invalid_or_incomplete_rows_do_not_get_scored(change):
    adapter = replies(320)
    change(adapter)
    with pytest.raises(ValueError):
        ml.compare(replies(600), adapter)
