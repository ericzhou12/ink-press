"""Test the bookkeeping and the smallest possible reweighting without reading any answer key."""

from fractions import Fraction
from itertools import combinations, product

import pytest

from .failure_cost import LIMIT, PAIRS, PRIMARY, SETTINGS, Counts, counts, panels, report, scenario, to_tie


def test_frozen_totals():
    out = report()
    assert out["primary_100"] == {
        name: {"tokens": t, "wrong_stop": w, "cutoff": c}
        for name, t, w, c in [
            ("release", 47108, 1, 4),
            ("grpo", 35426, 4, 1),
            ("sft", 41922, 2, 0),
            ("ordinary", 32328, 1, 0),
            ("permuted", 46994, 0, 3),
        ]
    }
    values = out["comparisons"]["grpo_vs_sft"]
    assert [r["saved"] for r in values] == [6496, 1888, -2720, -1184]
    assert values[1]["nearest_tie"]["shift"] == "944/15265"
    data = {k: Counts(**v) for k, v in out["primary_100"].items()}
    for a, b, w, c in [
        ("grpo", "sft", Fraction(6496, 3), Fraction(6496, 3)),
        ("grpo", "sft", 3248, 0),
        ("grpo", "release", 3894 + 100, 100),
        ("sft", "release", 5186 + 400, 100),
        ("ordinary", "permuted", 14666 + 300, 100),
    ]:
        assert data[a].cost(w, c) == data[b].cost(w, c)


def check_tie(margins):
    """Certify optimality using a bound valid for every set of nonnegative shares summing to one."""
    result = to_tie(margins)
    n = len(margins)
    if result is None:
        assert min(margins.values()) > 0 or max(margins.values()) < 0
        return
    p = Fraction(1, n)
    q = dict.fromkeys(margins, p)
    for src, dst, share in result["moves"]:
        q[src] -= Fraction(share)
        q[dst] += Fraction(share)
    delta = Fraction(result["shift"])
    assert min(q.values()) >= 0 and sum(q.values()) == 1
    assert sum(q[k] * v for k, v in margins.items()) == 0
    assert sum(abs(x - p) for x in q.values()) == 2 * delta
    # A bounded function in [0,1] changes its expectation by at most total variation.
    # At a tie, E_q[min(1,(x-low)/t)] <= -low/t for any t>0. One bound must be sharp.
    values = [v if sum(margins.values()) >= 0 else -v for v in margins.values()]
    low = min(values)
    bounds = [
        p * sum(min(1, Fraction(v - low, t)) for v in values) + Fraction(low, t)
        for t in {v - low for v in values if v > low}
    ]
    assert max([0, *bounds]) == delta


def test_extreme_and_tied_cases():
    for margins in product(range(-2, 3), repeat=4):
        check_tie(dict(enumerate(margins)))
    with pytest.raises(ValueError, match="No task"):
        to_tie({})


@pytest.mark.parametrize(("a", "b"), PAIRS)
def test_every_omission_and_tie(a, b):
    data = panels()
    for w, c in SETTINGS:
        row = scenario(data[a], data[b], w, c)
        changes = {k: data[b][k].cost(w, c) - data[a][k].cost(w, c) for k in PRIMARY}
        check_tie(changes)
        assert row["saved"] == sum(changes.values())
        for n in (1, 2):
            totals = [sum(changes[k] for k in keep) for keep in combinations(PRIMARY, len(PRIMARY) - n)]
            stats = row["omitting"][str(n)]
            assert stats == {
                "lower_cost_for_first": sum(t > 0 for t in totals),
                "ties": totals.count(0),
                "smallest_saving": min(totals),
                "largest_saving": max(totals),
                "total": len(totals),
            }


def test_invalid_inputs(tmp_path):
    row = {"questions": 10, "a_right": 8, "a_cut_off": 1, "a_tokens": 210}
    assert counts(row, "a", 10) == Counts(2100, 1, 1)
    for change in (
        {"questions": 9},
        {"a_right": 10},
        {"a_cut_off": False},
        {"a_tokens": 1.5},
        {"a_tokens": LIMIT + 1},
        {"a_tokens": 210.25},
    ):
        with pytest.raises(ValueError, match="Invalid task"):
            counts(row | change, "a", 10)
    for w, c in [(3, 4), (0, -1)]:
        with pytest.raises(ValueError, match="penalty"):
            Counts(10, 0, 0).cost(w, c)
    with pytest.raises(ValueError, match="paired"):
        scenario({}, {}, 0, 0)
    path = tmp_path / "gym-transfer-1"
    path.mkdir()
    (path / "readout.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected report"):
        panels(tmp_path)
