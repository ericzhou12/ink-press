"""Cross-check each distinct observed time, not just the one-minute illustration."""

from itertools import combinations_with_replacement

import pytest

from .request_time import analyze, compare_times, layouts


def brute_force(a, b):
    return all(sum(t <= d for t in a) <= sum(t <= d for t in b) for d in set(a) | set(b))


def test_order_statistic_including_ties_and_misses():
    examples = [v for n in range(4) for v in combinations_with_replacement((0.5, 60, 60.001), n)]
    for a in examples:
        for b in examples:
            result = compare_times(a, b)
            assert result["never_behind"] is brute_force(a, b)
            assert result["by_second"][60] == [sum(t <= 60 for t in arm) for arm in (a, b)]


def test_archive_vs_direct_count_at_every_event():
    items, jobs = layouts()
    for name, arms in jobs.items():
        result, times = analyze(items, arms)
        assert result["all"]["correct"] == [177, 179]
        assert result["all"]["never_behind"] and brute_force(*times)
        assert len(result["without_set"]) == 10
        assert all(row["never_behind"] for row in result["without_set"].values())
        assert all(row["never_behind"] for row in result["by_seed"].values())
        if name == "single_job":
            assert result["all"]["by_second"][60] == [53, 170]
            assert [result["by_seed"][s]["by_second"][60] for s in range(3)] == [[21, 56], [17, 58], [15, 56]]
            assert result["faster"] == 172 and result["slower"] == 8
            assert result["mean_reduction"] == pytest.approx(0.31566948)
            assert result["p95_s"] == pytest.approx([103.49379, 59.58131])
        else:
            assert result["all"]["by_second"][60] == [48, 169]
            assert result["faster"] == 173 and result["slower"] == 7


def test_wrong_and_truncated_replies_never_earn_a_completion():
    items = [{"item_id": "x", "expected": "2", "set_id": "g"}]
    good = {"finish_reason": "stop", "seconds": 60, "completion_tokens": 10, "response": " 2 "}
    rows = {("x", 0): good, ("x", 1): good | {"finish_reason": "length"}, ("x", 2): good | {"response": "3"}}
    report, times = analyze(items, [rows, rows])
    assert times == [[60], [60]]
    assert report["all"]["by_second"][60] == [1, 1]
    assert report["without_set"]["g"]["correct"] == [0, 0]
