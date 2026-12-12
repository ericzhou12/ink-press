"""The share of a reply on its numbered steps: what counts as a step's line, and the recorded shares."""

import json

from .readout import load
from .step_share import RUN, shares, step_lines


def test_a_step_line_opens_on_a_number_from_one_to_twelve():
    reasoning = "\n".join(
        [
            "Initial: amber 27, birch 6.",  # no number at the start
            "Step1: move 8: amber 19.",
            "2 remove 4 from birch: birch 2.",
            " 3. double birch: 4.",
            "27 units are left in amber.",  # a count, past the twelfth step
            "13 is not a step.",
            "12 swap: amber 4, birch 19.",
        ]
    )
    characters, found = step_lines(reasoning)
    assert found == {1, 2, 3, 12}
    assert characters == sum(len(line) for line in reasoning.split("\n")[1:4]) + len("12 swap: amber 4, birch 19.")
    assert step_lines("") == (0, set())


def test_shares_count_reasoning_and_answer_and_tolerate_a_missing_one():
    replies = [{"reasoning": "1 add: 5.\nplain line", "response": "5"}, {"reasoning": None, "response": None}]
    assert shares(replies) == {
        "replies": 2,
        "replies_that_number_every_step": 0,
        "characters": 21,
        "characters_on_step_lines": 9,
        "characters_of_the_answer": 1,
        "share_on_step_lines": round(9 / 21, 4),
        "share_of_the_answer": round(1 / 21, 4),
    }


def test_the_recorded_shares_are_those_of_the_saved_replies():
    recorded = json.loads((RUN / "step-share.json").read_text())
    assert set(recorded) == {"release", "adapter"}
    for arm, record in recorded.items():
        assert record == shares(load(str(RUN / arm / "replies.jsonl")))
        assert record["replies"] == 180 and record["replies_that_number_every_step"] == 178
    assert recorded["release"]["share_on_step_lines"] == 0.7468
    assert recorded["adapter"]["share_on_step_lines"] == 0.7385
    assert recorded["release"]["characters"] == 184920 and recorded["adapter"]["characters"] == 97711
