"""Check the inclusive frontier by independently bisecting sorted success lengths."""

from bisect import bisect_right
from itertools import combinations

import pytest

from .gym_paired_recount import Outcome
from .transfer_budgets import LIMIT, MATCHES, PRIMARY, compare, curves, intervals, panels, report


def expand(segments):
    result = []
    for start, end, sign in segments:
        assert len(result) == start and start <= end and sign in {-1, 0, 1}
        result.extend([sign] * (end - start + 1))
    assert len(result) == LIMIT + 1
    return result


def test_inclusive_endpoint_and_exclusions():
    rows = {
        n: Outcome(*args)
        for n, args in enumerate(
            [
                ("ab", True, 1, False),
                ("ab", False, 2, False),
                ("ab", False, LIMIT, True),
                ("ab", True, LIMIT, False),
                ("course_schedule", True, 1, False),
                ("rotten_oranges", True, 1, False),
            ]
        )
    }
    assert curves(rows)["ab"] == [0] + [1] * (LIMIT - 1) + [2]
    assert intervals([0, -3, -1, 0, 1, 2]) == [[0, 0, 0], [1, 2, -1], [3, 3, 0], [4, 5, 1]]
    with pytest.raises(ValueError, match="Unpaired"):
        compare(rows, {k: v for k, v in rows.items() if k})
    with pytest.raises(ValueError, match="Unpaired"):
        compare(rows, rows | {0: rows[4]})


@pytest.mark.parametrize(
    ("a", "b", "area", "survive"),
    [("ordinary", "permuted", 13420, (10, 43)), ("grpo", "release", 8269, (8, 31)), ("grpo", "sft", 4576, (0, 1))],
)
def test_all_thresholds_and_omissions(a, b, area, survive):
    arms = panels()
    result = compare(arms[a], arms[b])
    for n in (0, 1, 2):
        minima = [100] * (LIMIT + 1)
        failures = {}
        for excluded in combinations(sorted(PRIMARY), n):
            x, y = (
                sorted(r.tokens for r in arms[key].values() if r.task in PRIMARY.difference(excluded) and r.right)
                for key in (a, b)
            )
            diff = [bisect_right(x, i) - bisect_right(y, i) for i in range(LIMIT + 1)]
            minima = list(map(min, minima, diff))
            if min(diff) < 0:
                failures[excluded] = (next(i for i, v in enumerate(diff) if v < 0), min(diff))
            if n == 0:
                assert result["area_difference"] == area == sum(LIMIT - v for v in x) - sum(LIMIT - v for v in y)
                assert result["counts"] == {i: [bisect_right(x, i), bisect_right(y, i)] for i in result["counts"]}
        if n:
            check = result[f"omit_{n}"]
            assert check["never_lower"] == survive[n - 1] == check["tested"] - len(failures)
            assert {
                tuple(row["excluded"]): (row["first_loss"], row["minimum"]) for row in check["failures"]
            } == failures
            assert check["minimum_at_budget"] == {i: minima[i] for i in result["counts"]}
        assert expand(check["worst_intervals"] if n else result["intervals"]) == [(v > 0) - (v < 0) for v in minima]


def test_comparisons_and_crossings():
    r = report()
    assert set(r) == {f"{a}_vs_{b}" for a, b in MATCHES}
    assert r["ordinary_vs_permuted"]["intervals"] == [[0, 35, 0], [36, 63, 1], [64, 64, 0], [65, 1536, 1]]
    assert r["grpo_vs_release"]["intervals"] == [[0, 32, 0], [33, 1404, 1], [1405, 1536, 0]]
    assert r["grpo_vs_sft"]["intervals"] == [[0, 32, 0], [33, 1054, 1], [1055, 1069, 0], [1070, 1536, -1]]
