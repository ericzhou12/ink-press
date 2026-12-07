"""Checks for the offline rewrite-depth feasibility audit."""

import json
from collections import Counter
from pathlib import Path

from .rewrite_depth import audit, capacity, linear, parallel


def test_new_neighbors_wait_until_next_round():
    program = ("A#", "B#", "#B", "#B")
    assert parallel(program) == (("#B", "A#"), [(0, 1), (1, 0)])
    assert linear(program) == (("#B", "A#"), 4, 2)


def test_two_solvers_agree_with_completed_probe_keys():
    count = 0
    for num in (1, 2):
        path = Path(__file__).parent / "results" / f"gym-probe-{num}" / "items.jsonl"
        for item in map(json.loads, path.read_text().splitlines()):
            if item["task"] == "ab":
                question = item["messages"][1]["content"]
                program = question.split("following program:")[1].strip().splitlines()[0].split()
                assert " ".join(parallel(program)[0]) == " ".join(linear(program)[0]) == item["expected"]
                count += 1
    assert count == 12


def test_majority_answer_limits_unlike_pairs():
    assert capacity({0: (Counter("aaab"), Counter("aaac"))}) == {"pairs": 4, "different_answers": 2}


def test_matching_initial_moves_eliminates_the_short_design():
    assert audit(8)["stricter"]["pairs"] == 0
    result = audit(9)
    assert result["base"] == {"pairs": 328, "different_answers": 260}
    assert result["stricter"] == {"pairs": 128, "different_answers": 96}
