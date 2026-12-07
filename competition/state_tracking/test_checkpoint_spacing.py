"""Checks for the exploratory comparison of compact written states."""

import pytest

from .checkpoint_spacing import archive, ledger, opening, replay_errors

COPY = {"kind": "copy", "bins": ["a", "b"]}
ADD = {"kind": "add", "bins": ["a"], "amount": 3}


def test_copy_overwrites_destination_but_uses_source():
    assert opening({"a": 1, "b": 7}, ADD, COPY) == (False, {"a": 7, "b": 7}, {"a": 7, "b": 7})
    assert opening({"a": 1, "b": 7}, COPY, ADD) == (True, {"a": 10, "b": 7}, {"a": 4, "b": 7})
    assert opening({"a": 7, "b": 7}, COPY, ADD) == (True, {"a": 10, "b": 7}, {"a": 10, "b": 7})


def test_old_read_preserves_first_updates_to_other_bins():
    move = {"kind": "move", "bins": ["a", "b"], "amount": 2}
    assert opening({"a": 6, "b": 9}, move, ADD) == (True, {"a": 7, "b": 11}, {"a": 9, "b": 11})


def test_ledger_carries_omissions_and_rejects_bad_assignments():
    item = {"program": {"start": {"a": 4, "b": 5}, "operations": [COPY, ADD]}}
    log = ledger(item, {"reasoning": "1: a 5\n2: same\n1: a 7"}, 1)
    assert log[0]["a"] == 4 and log[2] == {"a": 5, "b": 5}
    for bad in ("2: a 4, a 8", "2: c 1", "1: a 2", "2: a ?", ""):
        with pytest.raises(ValueError):
            ledger(item, {"reasoning": bad}, 2)


def test_archived_opening_counts():
    summary = archive()
    assert summary["c1_linked"]["wrong"] == summary["c1_independent"]["wrong"] == 0
    assert summary["c2_linked"]["wrong"] == 11
    assert summary["c2_independent"]["wrong"] == 1
    assert summary["c2_linked"]["wrong_matching_stale"] == 0
    assert summary["c2"]["correct_with_state_error"] == 27

    assert summary["c2_correct"]["wrong_state_only_off_path"] == 26
    assert summary["c2_correct"]["off_path_with_invalid"] == 3
    assert summary["c2_correct"]["changed_before_last"] == 1
    assert summary["c2_incorrect"]["changed_before_last"] == 20
    assert summary["c2_incorrect"]["changed_any"] == 23


def test_suffix_overwrite_and_invalid_counts_are_distinct_from_query_errors():
    item = {"program": {"operations": [ADD, ADD, COPY, ADD]}, "query": "a", "expected": "10"}
    log = {2: {"a": -1, "b": 7}, 4: {"a": 10, "b": 7}}
    assert replay_errors(item, log) == ([], [2])
    log[2] = {"a": 7, "b": 6}
    assert replay_errors(item, log) == ([2], [])
