"""Check the rendered language with an independent interpreter and perturb every starting count."""

import hashlib
import json
import re
import sys
from collections import defaultdict

import pytest

from . import machine
from . import two_sources as panel


def from_text(text):
    body, question = text.split("\n\n")
    first, *steps = body.splitlines()
    bins = {k: int(n) for k, n in re.findall(r"the (\w+) bin contains (\d+) units", first)}
    assert len(steps) == 12 and len(bins) == 5
    for n, line in enumerate(steps, 1):
        prefix, sentence = line.split(". ", 1)
        assert prefix == str(n)
        if m := re.fullmatch(r"The (\w+) bin receives (\d+) units\.", sentence):
            bins[m[1]] += int(m[2])
        elif m := re.fullmatch(r"The (\w+) bin gives up (\d+) units\.", sentence):
            bins[m[1]] -= int(m[2])
        elif m := re.fullmatch(r"The count in the (\w+) bin is multiplied by two\.", sentence):
            bins[m[1]] *= 2
        elif m := re.fullmatch(r"(\d+) units leave the (\w+) bin and go to the (\w+) bin\.", sentence):
            bins[m[2]] -= int(m[1])
            bins[m[3]] += int(m[1])
        elif m := re.fullmatch(r"The (\w+) bin is refilled or drained until it matches the (\w+) bin\.", sentence):
            bins[m[1]] = bins[m[2]]
        elif m := re.fullmatch(r"The (\w+) bin and the (\w+) bin trade their whole contents\.", sentence):
            bins[m[1]], bins[m[2]] = bins[m[2]], bins[m[1]]
        else:
            raise AssertionError("Unknown instruction")
        assert min(bins.values()) >= 0
    a, b = re.search(r"in the (\w+) and (\w+) bins combined", question).groups()
    return bins[a] + bins[b]


def test_text_and_independent_sensitivity():
    programs = set()
    grouped = defaultdict(dict)
    for pilot in (True, False):
        for row in panel.build(pilot):
            text = row["messages"][1]["content"]
            answer = from_text(text)
            assert 10 <= answer <= 99 and str(answer) == row["expected"]
            assert row["item_id"] == hashlib.sha256(text.encode()).hexdigest()[:24]
            # A +1 edit on each of five inputs must give the exact sensitivity signature.
            changes = {}
            for name, count in row["program"]["start"].items():
                modified = text.replace(f"{name} bin contains {count} units", f"{name} bin contains {count + 1} units")
                changes[name] = from_text(modified) - answer
            assert sorted(changes.values()) == ([0, 0, 0, 0, 2] if row["sources"] == 1 else [0, 0, 0, 1, 1])
            assert not any(changes[k] for k in row["query"])
            grouped[pilot, row["block"]][row["sources"], *row["edits"]] = row
            programs.add(json.dumps(row["program"]["operations"], sort_keys=True))
    assert len(grouped) == len(programs) == 12
    for group in grouped.values():
        assert len(group) == 8
        for i in range(2):
            for j in range(2):
                a, b = group[1, i, j], group[2, i, j]
                assert a["program"] == b["program"]
                assert sum(x != y for x, y in zip(a["query"], b["query"], strict=True)) == 1
                ops = a["program"]["operations"]

                def sizes(r, ops=ops):
                    paths = [set(machine.depends_on(ops, x)) for x in r["query"]]
                    return len(set.union(*paths)), [
                        sum(ops[n]["kind"] not in ("swap", "copy") for n in p) for p in paths
                    ]

                depth, counts = sizes(a)
                assert (depth, counts) == sizes(b) and depth == a["depth"] == b["depth"] >= 6 and min(counts) > 0
                assert a["expected"] == group[1, i, 1 - j]["expected"] != group[1, 1 - i, j]["expected"]
        assert len({group[2, i, j]["expected"] for i in range(2) for j in range(2)}) == 4


@pytest.mark.parametrize(
    ("pilot", "digest", "count"),
    [
        (False, "05ac800ffddf7b78f0f0fb88a0b255424a4dba32317b910aa6c9f166c9793be2", 80),
        (True, "0028f39080d3a96875e6663525af606fb6f4cc8db2e830f5110c15852f5a4d1c", 16),
    ],
)
def test_blind_requests(tmp_path, monkeypatch, pilot, digest, count):
    path = tmp_path / "requests.jsonl"
    monkeypatch.setattr(sys, "argv", ["two_sources", "--out", str(path)] + (["--pilot"] if pilot else []))
    panel.main()
    blob = path.read_bytes()
    assert hashlib.sha256(blob).hexdigest() == digest
    rows = list(map(json.loads, blob.splitlines()))
    assert len({r["item_id"] for r in rows}) == len(rows) == count
    assert all(set(row) == {"item_id", "messages"} for row in rows)
