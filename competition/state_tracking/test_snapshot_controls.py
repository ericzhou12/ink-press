"""Reconstruct the prototype labels from the displayed text with a separate swap implementation."""

import re
from collections import Counter, defaultdict

from .snapshot_controls import controls


def test_rendered_cases_are_crossed():
    cases = list(controls())
    assert len(cases) == len({(r["history"], r["note"]) for r in cases}) == 384
    cells = defaultdict(list)
    for r in cases:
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
        cells[r["group"], r["prose"], r["final_first"]].append(r)
    assert len(cells) == 96
    for group in cells.values():
        assert len(group) == 4 and len({len(r["note"]) for r in group}) == 1
        for key in ("history", "note"):
            assert len({r[key] for r in group}) == 2
            assert len(Counter((r[key], r["consistent"]) for r in group)) == 4
        assert len({"".join(sorted(r["note"])) for r in group}) == 1
        assert len({"".join(sorted(r["history"])) for r in group}) == 1
