"""Test the observed lower bounds by trying every within-question pairing."""

from itertools import product

import pytest

from .request_time import layouts
from .sampling_ranges import analyze, extremes, questions, summary


def test_observed_bounds_against_exhaustive_pairs():
    items, jobs = layouts()
    rows = questions(items, jobs["single_job"])
    base, rl = jobs["separate_jobs"]
    for item, row in zip(items, rows, strict=True):

        def credit(r, target=item["expected"]):
            return (768 - r["completion_tokens"]) * int(
                r["finish_reason"] == "stop" and (r["response"] or "").strip() == target
            )

        draws = [[arm[item["item_id"], s] for s in range(3)] for arm in (base, rl)]
        pairs = list(product(*draws))
        assert min(a["completion_tokens"] - b["completion_tokens"] for a, b in pairs) == row["gap"]
        assert min(credit(b) - credit(a) for a, b in pairs) == row["credit_gap_units"]
    out = analyze(rows)
    assert out["all"]["strictly_shorter"] == out["all"]["questions"] == 60
    assert out["all"]["gap_min_median_max"] == [4, 95.5, 274]
    assert out["all"]["generated_tokens"] == [20105, 14459]
    assert out["all"]["credit_wins_ties_losses"] == [59, 0, 1]
    assert out["all"]["min_credit_change"] == pytest.approx(5171 / (60 * 768))
    assert len(out["by_set"]) == 10
    assert all(g["questions"] == 6 and g["min_credit_change"] > 0 for g in out["by_set"].values())
    assert out["all_six_correct"]["questions"] == 56
    assert out["all_six_correct"]["min_saving_fraction"] == pytest.approx(0.28502467)


def test_select_credit_and_length_separately():
    good = {"completion_tokens": 23, "response": " 3 ", "finish_reason": "stop"}
    wrong = good | {"completion_tokens": 7, "response": "2"}
    cutoff = good | {"completion_tokens": 768, "finish_reason": "length"}
    assert extremes([wrong, good, cutoff], "3") == (7, 768, 0, 745, 1)
    assert extremes([wrong, cutoff, wrong], "3") == (7, 768, 0, 0, 0)


def test_tied_lengths_reversed_credit_and_empty_subset():
    good = {"completion_tokens": 10, "response": "3", "finish_reason": "stop"}
    base = {("x", s): good for s in range(3)}
    rl = base | {("x", 2): good | {"response": "0"}}
    item = [{"item_id": "x", "set_id": 5, "expected": "3"}]
    result = analyze(questions(item, [base, rl]))
    assert result["all"]["strictly_shorter"] == 0
    assert result["all"]["credit_wins_ties_losses"] == [0, 0, 1]
    assert result["all_six_correct"] == {"questions": 0}
    assert summary(questions(item, [base, base]))["credit_wins_ties_losses"] == [0, 1, 0]
