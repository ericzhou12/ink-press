"""Tests for the name-aware reading of archived pairs."""

import pytest

from .binding_probe import rows
from .named_updates import count, events, read_pair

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
