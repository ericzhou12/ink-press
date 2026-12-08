"""Reconstruct the prototype labels from the displayed text with a separate swap implementation."""

import re
from collections import Counter, defaultdict

from .snapshot_controls import controls, single_bin_control


def replay(r):
    start = dict(re.findall(r"([ABCD])=(\d+)", r["history"]))
    swaps = re.findall(r"\b([ABCD])([ABCD])\b", r["history"])
    assert len(swaps) == 5 and len(start) == 4
    steps = {}
    for i, (x, y) in enumerate(swaps, 1):
        start[x], start[y] = start[y], start[x]
        steps[i] = start.copy()
    reports = {
        int(k): dict(re.findall(r"([ABCD])(?: held |=)(\d+)", s))
        for k, s in re.findall(r"After step (\d), ([^.]+)\.", r["note"])
    }
    assert reports[5] == steps[5]
    assert (reports[3] == steps[3]) == r["consistent"]
    assert sorted(reports[3].values()) == sorted(steps[3].values())
    return swaps, reports


def test_rendered_cases_are_crossed():
    cases = list(controls())
    assert len(cases) == len({(r["history"], r["note"]) for r in cases}) == 384
    cells = defaultdict(list)
    for r in cases:
        swaps, reports = replay(r)
        # A shortcut with no access to the initial state or the first three operations.
        [untouched] = set("ABCD").difference(*swaps[3:])
        assert (reports[3][untouched] == reports[5][untouched]) == r["consistent"]
        cells[r["group"], r["prose"], r["final_first"]].append(r)
    assert len(cells) == 96
    for group in cells.values():
        assert len(group) == 4 and len({len(r["note"]) for r in group}) == 1
        for key in ("history", "note"):
            assert len({r[key] for r in group}) == 2
            assert len(Counter((r[key], r["consistent"]) for r in group)) == 4
        assert len({"".join(sorted(r["note"])) for r in group}) == 1
        assert len({"".join(sorted(r["history"])) for r in group}) == 1


def test_no_single_bin_can_resolve_the_balanced_alternative():
    rows = list(single_bin_control())
    assert len({(r["history"], r["note"]) for r in rows}) == len(rows) == 120
    for key in ("history", "note"):
        weights = Counter()
        for r in rows:
            weights[r[key], r["consistent"]] += r["weight"]
        assert all(weights[value, True] == weights[value, False] for value, _ in weights)

    cells = defaultdict(list)
    for r in rows:
        _, reports = replay(r)
        cells[r["history"], r["prose"], r["final_first"]].append((reports[3], r))
    assert len(cells) == 24
    for group in cells.values():
        assert len(group) == 5
        assert sum(r["weight"] for _, r in group) == 8
        for bin_name in "ABCD":
            # Even knowing the history, rendering and the chosen bin's true value,
            # the best label per observed value classifies only six of eight weighted rows.
            by_value = defaultdict(Counter)
            for report, row in group:
                by_value[report[bin_name]][row["consistent"]] += row["weight"]
            assert sum(max(counts.values()) for counts in by_value.values()) == 6
