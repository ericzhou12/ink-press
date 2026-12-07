"""Tests for the descriptive audit of written inventory updates."""

from collections import Counter

import pytest

from .written_updates import matches, segments, study, updates


def test_labels_are_not_values_and_inline_steps_are_separate():
    text = "Step1 A12. Step 2 b=8.\n3) c=14.\n10. d=9\n12: a=20"
    assert segments(text, "first") == {
        1: [Counter([12])],
        2: [Counter([8])],
        3: [Counter([14])],
        10: [Counter([9])],
        12: [Counter([20])],
    }
    assert segments(text, "standalone")[1] == [Counter()]
    assert not matches(Counter([1]), segments(text, "first")[1])
    assert not matches(Counter([8, 12]), segments(text, "first")[1])


def test_no_pooling_across_steps_or_repetitions():
    text = "2. a=3\n2. b=8\n3. a=4, b=4"
    parts = segments(text, "any")
    assert not matches(Counter([3, 8]), parts[2])
    assert matches(Counter([8]), parts[2])
    assert not matches(Counter([8]), segments(text, "first")[2])
    assert matches(Counter([4, 4]), parts[3])
    assert not matches(Counter([4, 4]), [Counter([4])])
    assert not matches(Counter([4]), [])
    with pytest.raises(ValueError, match="Unknown"):
        segments(text, "best")


def test_destination_multiplicity_relevance_and_operand_exclusions():
    item = {
        "program": {
            "start": {"a": 8, "b": 4, "c": 9},
            "operations": [
                {"kind": "move", "bins": ["a", "b"], "amount": 2},
                {"kind": "copy", "bins": ["a", "c"]},
                {"kind": "swap", "bins": ["a", "b"]},
                {"kind": "remove", "bins": ["b"], "amount": 3},
            ],
        },
        "query": "b",
        "expected": "6",
        "depth": 3,
    }
    assert updates(item) == [
        (Counter([6, 6]), True, False),
        (Counter([9]), False, True),
        (Counter([6, 9]), False, True),
        (Counter([6]), True, True),
    ]
    with pytest.raises(ValueError, match="Interpreter"):
        updates(item | {"expected": "7"})


def test_archived_shared_sets_and_control_counts():
    report = study("heldout-1", "any")
    assert report["complete_sets"] == 9 and report["shared_items"] == 54
    for arm in report["arms"].values():
        assert arm["all"]["steps"] == 648
        assert arm["on_path"]["steps"] + arm["off_path"]["steps"] == arm["arithmetic"]["steps"] == 495
        assert arm["on_path"]["hits"] + arm["off_path"]["hits"] == arm["arithmetic"]["hits"]
    assert report["arms"]["e-grpo-1"]["all"]["hits"] == 638
