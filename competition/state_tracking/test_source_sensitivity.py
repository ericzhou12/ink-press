"""Cross-check reverse sensitivities by changing the amounts in the displayed English."""

import re

import pytest

from . import source_sensitivity as audit
from . import two_sources
from .test_two_sources import from_text


def test_all_displayed_amounts():
    checked = 0
    for row in two_sources.build():
        text = row["messages"][1]["content"]
        # Add one unit of slack everywhere before changing an amount. A few starting
        # inventories otherwise hit zero. Affine coefficients do not depend on this shift.
        text = re.sub(r"contains (\d+) units", lambda m: f"contains {int(m[1]) + 1} units", text)
        original = from_text(text)
        _, amounts = audit.derivatives(row["program"]["operations"], row["query"])
        lines = text.split("\n")
        for i, sentence in enumerate(lines[1:13]):
            prefix, step = sentence.split(". ", 1)
            match = re.search(r"(\d+) units", step)
            if match is None:
                assert i not in amounts
                continue
            changed = lines.copy()
            changed[i + 1] = prefix + ". " + step[: match.start()] + str(int(match[1]) + 1) + step[match.end(1) :]
            assert from_text("\n".join(changed)) - original == amounts[i]
            checked += 1
    assert checked == 504


def test_panel():
    report = audit.audit()
    first, second = report["totals_by_sources"].values()
    assert report["programs"] == 10 and report["same_absolute_coefficients"] == 3
    assert first["relevant_steps"] == second["relevant_steps"] == 66
    assert first["arithmetic_visits"] == second["arithmetic_visits"] == 36
    assert (first["shared_steps"], second["shared_steps"]) == (15, 4)
    assert (first["nonzero_amounts"], second["nonzero_amounts"]) == (29, 32)
    assert (first["doubled_amounts"], second["doubled_amounts"]) == (7, 0)
    assert (first["absolute_weight"], second["absolute_weight"]) == (36, 32)
    assert (first["zero_amount_programs"], second["zero_amount_programs"]) == (0, 1)


def test_synthetic_double_copy_and_move():
    roots, amounts = audit.derivatives(
        [
            {"kind": "add", "bins": ["a"], "amount": 4},
            {"kind": "double", "bins": ["a"]},
            {"kind": "copy", "bins": ["b", "a"]},
            {"kind": "move", "bins": ["b", "a"], "amount": 1},
        ],
        ["a", "b"],
    )
    assert roots == {"a": 4} and amounts == {0: 4, 3: 0}
    with pytest.raises(ValueError, match="Unknown operation"):
        audit.derivatives([{"kind": "unknown", "bins": ["a"]}], ["a", "b"])
