"""Cross-check the repeatability curves with direct counts, including ties and dropped sets."""

from itertools import combinations, combinations_with_replacement, product

import pytest

from .repeat_spread import measurements, never_behind, report, summarize
from .request_time import layouts


def test_every_tolerance_with_ties_and_missing_successes():
    samples = [x for n in range(4) for x in combinations_with_replacement((0, 1, 2), n)]
    for a, b in product(samples, repeat=2):
        assert never_behind(a, b) is all(sum(x <= t for x in a) <= sum(y <= t for y in b) for t in (0, 1, 2))


def test_scaling_boundary_and_incorrect_answers():
    item = {"item_id": "x", "set_id": "g", "expected": "2"}

    def arm(n):
        return {
            ("x", i): {"completion_tokens": n * t, "finish_reason": "stop", "response": " 2 "}
            for i, t in enumerate((5, 6, 6))
        }

    a, b = arm(50), arm(10)
    pair = summarize(measurements([item], [a, b], "completion_tokens"))
    assert pair["median_range"] == [50, 10]
    assert pair["median_relative_range"] == [0.2, 0.2]
    assert pair["by_percent"][20] == [1, 1]
    assert pair["by_percent"][10] == [0, 0]
    b["x", 1]["response"] = "1"
    a["x", 2]["finish_reason"] = "length"
    assert summarize(measurements([item], [a, b], "completion_tokens"))["all_correct"] == [0, 0]


@pytest.mark.parametrize(
    ("metric", "counts", "wins", "exceptions"),
    [("tokens", [21, 50], 50, 2), ("single_job", [22, 46], 48, 2), ("separate_jobs", [23, 41], 46, 1)],
)
def test_all_archived_boundaries_and_omissions(metric, counts, wins, exceptions):
    items, jobs = layouts()
    arms = jobs["single_job" if metric == "tokens" else metric]
    field = "completion_tokens" if metric == "tokens" else "seconds"
    observed = report()[metric]
    assert observed["all"]["by_percent"][20] == counts
    assert observed["all"]["all_correct"] == [57, 59]
    assert observed["all"]["narrower_relative"] == wins
    assert observed["six_correct"]["questions"] == 56
    assert observed["six_correct"]["never_behind"]
    if metric == "tokens":
        assert observed["all"]["median_range"] == [88, 22.5]
        assert all(row["never_behind"] for row in observed["two_draws"].values())

    # Sweep successes in order, counting both arms together at any tie.
    events = []
    for item in items:
        for change, arm in zip((-1, 1), arms, strict=True):
            rows = [arm[item["item_id"], seed] for seed in (0, 1, 2)]
            if all(
                row["finish_reason"] == "stop" and (row["response"] or "").strip() == item["expected"] for row in rows
            ):
                values = [row[field] for row in rows]
                events.append((max(values) / min(values), item["set_id"], change))
    groups = sorted({item["set_id"] for item in items})
    events.sort()
    for n in range(4):
        reversals = []
        for removed in combinations(groups, n):
            gaps = {}
            for edge, group, change in events:
                if group not in removed:
                    gaps[edge] = gaps.get(edge, 0) + change
            total = 0
            for gap in gaps.values():
                total += gap
                if total < 0:
                    reversals.append(removed)
                    break
        if n:
            assert observed["omissions_breaking_dominance"][n] == reversals
            assert len(reversals) == (exceptions if n == 3 else 0)
        else:
            assert observed["all"]["never_behind"] and not reversals
