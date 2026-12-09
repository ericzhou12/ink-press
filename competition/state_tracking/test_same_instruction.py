"""Regression and negative tests for the identical-instruction audit."""

import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from .machine import run
from .same_instruction import audit, evaluate, fragments, outcomes, pairs, panels, read
from .written_updates import segments


def test_side_specific_digits_and_ambiguity():
    assert outcomes((2, 14), (2, 31), 14, 31)["distinct"]
    for a, b in [((14,), (14,)), ((14, 31), (31,)), ((), (31,)), ((31,), (14,))]:
        assert not outcomes(a, b, 14, 31)["distinct"]
    assert outcomes((31,), (14,), 14, 31)["swapped"]
    assert outcomes((31, 14), (31,), 14, 31)["last"]
    assert outcomes((), (31,), 14, 31)["missing"]


def test_reader_never_uses_a_second_mention_or_the_step_number():
    text = "Step 5: A14. Step 6: 3 = 23\n5: 31\n7. skip\n29"
    assert read(text) == {5: (14,), 6: (3, 23), 7: ()}
    assert fragments(text)[5].strip() == ": A14."
    assert read("") == {}


def test_history_filters_and_literal_instruction():
    items, _ = panels()["development"]
    rows = deepcopy(items[:6])
    first = next(c for c in pairs(rows) if c[-1])
    assert first[1:] == (5, rows[0]["item_id"], rows[1]["item_id"], 14, 31, True)
    for row in rows:
        row["messages"][1]["content"] += " 14"
    assert (*first[:-1], False) in set(pairs(rows))
    rows[0]["messages"][1]["content"] = rows[0]["messages"][1]["content"].replace("Remove 2 ", "Subtract 2 ")
    assert first[:-1] not in {c[:-1] for c in pairs(rows)}
    rows[1]["query"] = "amber"
    with pytest.raises(ValueError, match="Unmatched"):
        list(pairs(rows))
    with pytest.raises(ValueError, match="six"):
        list(pairs(items[:5]))


def test_missing_lines_do_not_disappear():
    cases = [("g", 5, "a", "b", 14, 31, True), ("g", 5, "b", "c", 31, 42, True)]
    rows = {(key, 0): {"reasoning": text} for key, text in zip("abc", ["5 A14", "5 A31", None], strict=True)}
    counts = evaluate(cases, {"model": rows})
    assert counts["strict"]["pairs"] == 2
    assert counts["strict"]["lines"] == 3
    assert counts["first_per_set"]["pairs"] == 1
    assert counts["strict"]["counts"]["model/0"] == {"distinct": 1, "swapped": 0, "missing": 1, "last": 1}


def test_archived_counts_and_independent_reader_agree():
    result = Path(__file__).parent / "results/written-updates/same-instruction.json"
    assert audit() == json.loads(result.read_text())
    for items, arms in panels().values():
        selected = [c for c in pairs(items) if c[-1]]
        for rows in arms.values():
            for row in rows.values():
                text = row["reasoning"] or ""
                assert {i: [Counter(v)] for i, v in read(text).items()} == segments(text, "first")
        assert selected


def test_shared_exception_is_numeric_and_not_a_missed_label():
    items, arms = panels()["seed_stability"]
    key = "ss1-dev-bins-0005::depth-1"
    example = next(c for c in pairs(items) if c[1] == 12 and c[2] == key and c[-1])
    assert example[4:6] == (28, 32)
    for arm, rows in arms.items():
        row = rows[key, 0]
        assert row["response"].strip() == "20"
        assert "B=23" in fragments(row["reasoning"])[5]
        assert ("B=28" if arm == "release" else "B=25") in fragments(row["reasoning"])[12]


def test_off_path_using_forward_perturbations():
    """The backward dependency filter must agree with changing the post-update count."""
    for items, _ in panels().values():
        lookup = {r["item_id"]: r for r in items}
        for _, step, a, b, u, v, strict in pairs(items):
            if not strict:
                continue
            for uid, expected in ((a, u), (b, v)):
                row = lookup[uid]
                ops = row["program"]["operations"]
                after = run(row["program"]["start"], ops[:step])
                name = ops[step - 1]["bins"][0]
                assert after[name] == expected
                after[name] += 1
                assert run(after, ops[step:])[row["query"]] == int(row["expected"])
