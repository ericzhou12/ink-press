"""Distinguish template cues from ex post grades, token shares and available steps."""

import json
from pathlib import Path

import pytest

from .recheck_cues import BROAD, EXPLICIT, analyze, compare


@pytest.mark.parametrize(
    "cue",
    [
        "WAIT",
        "re-check",
        "recheck",
        "double check",
        "double‑check",
        "let me check",
        "hold on",
        "check again",
        "verify",
    ],
)
def test_cues(cue):
    assert EXPLICIT.findall(cue + ".") == BROAD.findall(cue + ".") == [cue]


def test_sensitivity():
    assert not EXPLICIT.search("Actually? Recalculate. Checking.")
    assert BROAD.findall("Actually? Recalculate. Checking.") == ["Actually", "?", "Recalculate", "Checking"]
    assert not BROAD.search("Waiting, checkpoint, checker, verification, rechecking, checks, unchecked.")


def test_pair_accounting():
    def row(t, length, stop="stop"):
        return {"reasoning": t, "completion_tokens": length, "finish_reason": stop, "response": "wait"}

    clean = "".join(f"{j}. value\n" for j in range(1, 13))
    left = {
        ("q", 0): row(clean.replace("1. value\n2.", "1. Wait. Check again.\n2."), 50),
        ("q", 1): row(None, 768, "length"),
        ("q", 2): row(clean, 15),
    }
    right = {
        ("q", 0): row(clean.replace("1. value\n2.", "1. Verify.\n2."), 45),
        ("q", 1): row("Wait", 20),
        ("q", 2): row(clean, 20),
    }
    result = compare([{"set_id": "s", "item_id": "q"}], left, right, [0, 1, 2], EXPLICIT)
    c = result["totals"]
    assert result["by_set"] == {"s": [1, 2]}
    assert c["pairs"] == 3 and c["both_stopped"] == 2 and c["aligned_replies"] == 2
    assert c["first_mentions"] == 2 and c["second_flagged_if_both_stopped"] == 1
    assert c["shared_cue"] == c["neither"] == c["first_marked_lines"] == c["shared_marked_lines"] == 1
    assert c["saved_neither"] == -5 and c["saved"] == 748


def test_recheck_archive():
    result = analyze()
    assert [d["first_labeled_count"] for d in result["lotus_step_9"]] == [22, 22, 22]
    assert [d["cue_between"] for d in result["lotus_step_9"]] == [False, True, True]
    assert [d["last_labeled_count"] for d in result["lotus_step_9"]] == [22, 27, 27]
    paired = result["release_vs_grpo"]["explicit"]
    assert paired["terms"] == ({"wait": 64}, {"wait": 26})
    assert paired["totals"]["saved_neither"] == 17474
    path = Path(__file__).parent / "results" / "written-updates" / "cues.json"
    assert json.dumps(result, sort_keys=True, indent=2) + "\n" == path.read_text()
