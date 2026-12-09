"""Independent forward labels, missing data and checks on the retrospective arithmetic subsets."""

import json
from copy import deepcopy

import pytest

from . import arithmetic_transfer as audit


def forward(item):
    """Propagate strings on every bin without reversing the program or inspecting the target."""
    state = dict.fromkeys(item["program"]["start"], "")
    for op in item["program"]["operations"]:
        a, *rest = op["bins"]
        match op["kind"]:
            case "copy":
                state[a] = state[rest[0]]
            case "swap":
                b = rest[0]
                state[a], state[b] = state[b], state[a]
            case "move":
                state[a] += "-"
                state[rest[0]] += "+"
            case kind:
                state[a] += {"add": "+", "remove": "-", "double": "D"}[kind]
    return state[item["query"]]


def test_paths_and_substrings_independently():
    pool = audit.generate("train", 50, 0)
    known = {forward(item) for item in pool}
    assert len(known) == 141
    for items, full, fragment in (
        (audit.generate("dev", 10, 0), 21, 14),
        (audit.generate("heldout", 10, 0), 25, 15),
        (audit.seed_recount.roster(), 14, 6),
    ):
        assert all(forward(i) == audit.arithmetic(i) for i in items + pool)
        assert sum(forward(i) not in known for i in items) == full
        assert sum(all(forward(i) not in path for path in known) for i in items) == fragment
    changed = deepcopy(pool[0])
    changed["expected"] = "-100"
    with pytest.raises(ValueError, match="simulator"):
        audit.arithmetic(changed)


def test_capture_direction_and_overwrites():
    ops = [
        {"kind": "double", "bins": ["a"]},
        {"kind": "move", "bins": ["a", "b"], "amount": 4},
        {"kind": "copy", "bins": ["a", "b"]},
        {"kind": "swap", "bins": ["a", "c"]},
        {"kind": "remove", "bins": ["b"], "amount": 1},
    ]
    prog = {"start": {"a": 5, "b": 3, "c": 1}, "operations": ops}
    for query, value, seq in (("a", 1, ""), ("b", 6, "+-"), ("c", 7, "+")):
        assert audit.arithmetic({"program": prog, "query": query, "expected": str(value)}) == seq


def test_no_imputed_successes():
    items = {name: {"expected": "1", "depth": 4} for name in "abc"}
    keys = [(name, 0) for name in items]
    row = {"response": "1", "completion_tokens": 100, "finish_reason": "stop"}
    # Opposite missingness on the two arms. Worst case grants the comparison a perfect missing answer.
    left = {keys[0]: row, keys[1]: row}
    right = {keys[0]: row | {"finish_reason": "length", "completion_tokens": 768}, keys[2]: row}
    r = audit.summarize(items, keys, left, right)
    assert r["scheduled"] == 3 and r["matched"] == 1
    assert r["grpo"]["right"] == 0 and r["grpo"]["cutoffs"] == 1
    assert r["joint_saved_fraction"] is None and r["worst_credit_gain"] == (668 - 668 * 2 - 768) / (3 * 768)


def test_reproduce_table():
    result = audit.report()
    assert (
        json.dumps(result, indent=2, allow_nan=False) + "\n"
        == (audit.RESULTS / "arithmetic-transfer/readout.json").read_text()
    )
    held = result["heldout_vs_release"]["absent"]
    assert held["matched"] == 23 and held["joint_shorter"] == held["joint_successes"] == 22
    assert held["worst_credit_gain"] > 0
    assert result["development_vs_c1-sft-2"]["absent"]["joint_shorter"] == 0
