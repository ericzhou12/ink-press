"""The saved text diagnostic must reject ambiguous passes and preserve token totals."""

from types import SimpleNamespace

import pytest

from .rank_text import classify, layout, measure


def lines():
    return [f"Step {n}: total = {n + 3}.\n" for n in range(1, 13)]


def test_only_line_start_labels_and_exactly_one_ordered_pass():
    batch = lines()
    assert layout("I will check step 2.\n" + "".join(batch))
    for changed in (batch[1:], batch + batch, batch[::-1], batch[:2] + batch[1:]):
        assert layout("".join(changed)) is None


def test_attribution_keeps_gaps_labels_and_tail_separate():
    batch = lines()
    text = "Start\n" + batch[0] + "check step 1\n" + "".join(batch[1:]) + "End"
    spans = layout(text)
    assert classify(0, spans) == "before"
    assert classify(text.index("Step 1"), spans) == "label"
    assert classify(text.index(": total"), spans) == "body"
    assert classify(text.index("check"), spans) == "between"
    assert classify(text.index("End"), spans) == "after"


class Characters:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return SimpleNamespace(ids=list(text), offsets=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids):
        return "".join(ids)


def test_token_accounting_and_residual_check():
    text = "".join(lines())
    row = {"response": "15", "reasoning": text, "completion_tokens": len(text) + 2 + 7}
    totals = measure(row, Characters(), layout(text))
    assert totals["label"] == sum(len(f"Step {n}") for n in range(1, 13))
    assert totals["answer"] == 2 and sum(totals.values()) == row["completion_tokens"]
    with pytest.raises(ValueError, match="difference"):
        measure(row | {"completion_tokens": 7}, Characters(), layout(text))
