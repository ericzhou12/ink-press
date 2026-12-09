"""Tests for the name-aware reading of archived pairs."""

import json
from pathlib import Path

import pytest

from .binding_probe import rows
from .named_updates import analyze, count, disagreements, events, read_ledger, read_pair

NAMES = ("amber", "birch", "cobalt", "dune")


def test_reader_is_independent_of_mention_order():
    assert read_pair("swap A and B: birch 24, amber = 5.", NAMES) == {"amber": 5, "birch": 24}
    assert read_pair("shift 2 -> amber 24; birch 5", NAMES) == {"amber": 24, "birch": 5}
    assert read_pair("A=5, B=24", NAMES) is None
    assert read_pair("amber5, birch24", NAMES) is None
    assert read_pair("A=5, birch24", NAMES, compact=True) == {"amber": 5, "birch": 24}
    assert read_pair("A=5, B=24", (*NAMES, "ash"), compact=True) is None


@pytest.mark.parametrize(
    "line",
    [
        "5, 24",
        "amber 5",
        "amber=5, amber=24",
        "A5, amber24",
        "amber 5, flax 24",
        "amber 5, birch 24?",
        "amber=5, birch=24+2",
        "amber=5, birch=24, dune=6",
        "amber=-5, birch=24",
        "amber=5-1=4, birch=24",
        "amber=5, birch=24.5",
        "this is not amber 5, birch 24",
    ],
)
def test_avoid_guessing(line):
    assert read_pair(line, NAMES, compact=True) is None


def test_all_synthetic_binding_controls():
    recovered = 0
    for row in rows():
        _, note, _, query = row["messages"][1]["content"].splitlines()
        names = query.split(", ")
        pair = read_pair(note, names, compact=True)
        if row["pair_id"] is None or row["style"] == "equation":
            assert pair is None
        else:
            assert [pair[n] for n in names] == row["expected"]
            recovered += 1
    assert recovered == 36


def test_keep_stale_duplicates_ties_and_missing_layouts_distinct():
    swap = {"kind": "swap", "bins": ["amber", "birch"]}
    move = {"kind": "move", "bins": ["amber", "birch"], "amount": 1}
    filler = {"kind": "add", "bins": ["cobalt"], "amount": 1}
    item = {
        "item_id": "q",
        "set_id": "s",
        "query": "cobalt",
        "program": {
            "start": dict(zip(NAMES, [5, 7, 2, 3], strict=True)),
            "operations": [swap, move, swap, move] + [filler] * 8,
        },
    }
    lines = ["birch 5, amber 7", "amber 6, birch 6", "amber 6, birch 6", "amber 7, birch 5"] + ["other"] * 8
    text = "\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
    assert list(events(item, text)) == [
        ("swap", "exact", True),
        ("move", "equal", True),
        ("swap", "equal", True),
        ("move", "reversed", True),
    ]
    rows_by_seed = {("q", 0): {"reasoning": text}, ("q", 1): {"reasoning": text + "\n12. duplicate"}}
    result = count([item], rows_by_seed, [0, 1])
    assert result["sets_exact_eligible"] == [[1, 4]]
    assert result["swap"]["layout"] == result["move"]["layout"] == 1
    assert result["swap"]["outside_exact"] == 1
    assert result["move"]["reversed"] == 1


def test_ledger_uses_the_written_result_and_abstains_on_conflicts():
    line = "Shift 3 units out of amber into birch: A=8-3=5, B=21+3=24. State A5 B24 C10 D7."
    assert read_pair(line, NAMES, compact=True) is None
    assert read_ledger(line, NAMES) == {"amber": 5, "birch": 24, "cobalt": 10, "dune": 7}
    assert read_ledger("amber 5, birch 24. amber 7.", NAMES) == {"birch": 24}
    assert read_ledger("amber 5 -> 7, birch 24 -> 22.", NAMES) == {"amber": 7, "birch": 22}
    assert read_ledger("amber=19+5=23, birch=1.2", NAMES) == {"amber": 23}
    assert read_ledger("amber7, A11, B12", NAMES) == {"birch": 12}
    assert read_ledger("A=7, B=3", (*NAMES, "ash")) == {"birch": 3}


def test_ledger_recovers_synthetic_pairs_and_keeps_unmentioned_bins_missing():
    for row in rows():
        _, note, _, query = row["messages"][1]["content"].splitlines()
        names = query.split(", ")
        ledger = read_ledger(note, names)
        assert [ledger.get(n) for n in names] == row["expected"]


@pytest.mark.parametrize("query, changes", [("amber", False), ("birch", False), ("cobalt", True)])
def test_exact_continuation_from_a_single_written_update(query, changes):
    # After swapping, amber holds 7. Copy that to cobalt and then overwrite amber.
    swap = {"kind": "swap", "bins": ["amber", "birch"]}
    copy = {"kind": "copy", "bins": ["cobalt", "amber"]}
    overwrite = {"kind": "copy", "bins": ["amber", "dune"]}
    filler = {"kind": "add", "bins": ["dune"], "amount": 1}
    item = {
        "query": query,
        "item_id": "q",
        "program": {
            "start": dict(zip(NAMES, [5, 7, 2, 3], strict=True)),
            "operations": [swap, copy, overwrite] + [filler] * 9,
        },
    }
    text = "1. amber 8, birch 5.\n" + "\n".join(f"{i}. other" for i in range(2, 13))
    arms = {
        a: {("q", 0): {"reasoning": v, "response": "8"}}
        for a, v in (("wrong", text), ("right", text.replace("8,", "7,")))
    }
    result = disagreements([item], arms, [0], "ledger")
    assert result["matched"]["both_readable"] == result["matched"]["right_both_readable_exact"] == 1
    assert result["matched"]["wrong_both_readable_exact"] == 0
    assert result["disagreements"]["right"] == []
    [event] = result["disagreements"]["wrong"]
    assert event["different_counts"] == {"amber": [7, 8]}
    assert event["changed_final_bins"] == ["cobalt"]
    assert event["changes_query"] is changes
    assert event["reported_matches_continuation"] is changes


def test_replay_named_updates():
    report = analyze()
    rows = report["paired_checks"]["ledger"]
    assert rows["matched"]["both_readable"] == 644
    assert len(rows["disagreements"]["adapter"]) == 11
    assert sum(row["changes_query"] for row in rows["disagreements"]["adapter"]) == 1
    summary = Path(__file__).parent / "results" / "written-updates" / "named.json"
    assert json.dumps(report, indent=2, sort_keys=True) + "\n" == summary.read_text()
