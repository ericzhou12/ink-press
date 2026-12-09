"""Check the XRD panel from the rendered requests and a separate Bragg-law calculation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import product

import pytest

from . import xrd_panel

# Rejected v1 blind requests: using each instrument's penultimate CAL solved every item.
REJECTED_V1 = (
    "7054f81df48f45bff14acb8cd8c3be58e94cbc4568066b851342190a6ce7630c",
    "374e1dd0eec2ca030856886728ea46b314ee0742d3d68c76dd8c0e732e8c62c5",
)


def _observations(prompt):
    _, log, question = prompt.split("\n\n")
    targets = re.findall(r"scan (S\d\d)", question)
    entries = [line.split() for line in log.splitlines()]
    scans = {line[1]: i for i, line in enumerate(entries) if line[0] == "SCAN"}
    assert len(scans) == 5 and scans[targets[0]] < scans[targets[1]]
    assert len({line[-2] for line in entries}) == 3
    assert all(re.fullmatch(r"[+-]\d+", line[-1]) for line in entries)
    assert all(0 < abs(int(line[-1])) <= 20 for line in entries if line[0] == "CAL")
    active, spacings = [], []
    for name in targets:
        i = scans[name]
        _, _, instrument, reported = entries[i]
        # Search backwards from each measurement independently of the generator's forward replay.
        j = max(k for k in range(i) if entries[k][:2] == ["CAL", instrument])
        active.append(j)
        theta = math.radians((int(reported) - int(entries[j][-1])) / 200)
        assert 0 < theta < math.pi / 2
        spacings.append(1.5406 / (2 * math.sin(theta)))
    assert spacings[0] != spacings[1]
    answer = "INCREASE" if spacings[1] > spacings[0] else "DECREASE"
    return entries, [scans[t] for t in targets], active, answer


def _shape(prompt):
    entries, targets, _, _ = _observations(prompt)
    roles = {entries[i][-2]: n for n, i in enumerate(targets)}
    return tuple((line[0], roles.get(line[-2], 2), i in targets) for i, line in enumerate(entries))


def test_disjoint_log_structures_and_independent_physics():
    shapes = defaultdict(set)
    rows = xrd_panel.build() + xrd_panel.build(pilot=True)
    assert len({row["item_id"] for row in rows}) == 112
    for row in rows:
        prompt = row["messages"][1]["content"]
        shapes[row["quartet_id"]].add(_shape(prompt))
        assert _observations(prompt)[-1] == row["expected"] == xrd_panel.reconstruct(prompt)
    assert len(shapes) == 28 and all(len(s) == 1 for s in shapes.values())
    assert len(set.union(*shapes.values())) == 28


def _changed_entry(left, right):
    intro, log, question = left["messages"][1]["content"].split("\n\n")
    other_intro, other_log, other_question = right["messages"][1]["content"].split("\n\n")
    assert intro == other_intro and question == other_question
    pairs = list(zip(log.splitlines(), other_log.splitlines(), strict=True))
    (index,) = [i for i, (a, b) in enumerate(pairs) if a != b]
    low, high = (line.split() for line in pairs[index])
    assert low[:2] == high[:2] and low[0] == "CAL"
    assert int(low[-1]) < int(high[-1])
    return index


@pytest.mark.parametrize(("pilot", "n"), [(False, 24), (True, 4)])
def test_crossed_numeric_edits_and_counterbalance(pilot, n):
    groups = defaultdict(dict)
    counts = Counter()
    for r in xrd_panel.build(pilot):
        groups[r["quartet_id"]][r["causal"], r["distractor"]] = r
    assert len(groups) == n
    for group in groups.values():
        assert set(group) == set(product(range(2), repeat=2))
        base = group[0, 0]
        entries, scans, active, _ = _observations(base["messages"][1]["content"])
        role = ("first", "second").index(base["causal_scan"])
        counts[base["causal_scan"], base["distractor_type"]] += 1
        for k in (0, 1):
            causal = _changed_entry(group[0, k], group[1, k])
            distractor = _changed_entry(group[k, 0], group[k, 1])
            assert causal == active[role]
            assert entries[distractor][1] == entries[causal][1]
            if base["distractor_type"] == "superseded":
                assert distractor < causal
                assert not any(e[0] == "SCAN" and e[2] == entries[causal][1] for e in entries[distractor:causal])
            else:
                assert distractor > scans[role]
            assert group[0, k]["expected"] != group[1, k]["expected"]
            assert group[k, 0]["expected"] == group[k, 1]["expected"]
    assert counts == dict.fromkeys(product(("first", "second"), ("superseded", "later")), n // 4)
    rules = ("raw", "first_offset", "last_offset", "offset_only", "best_edited_value")
    assert xrd_panel.shortcut_summary(pilot) == {"items": 4 * n, "correct": dict.fromkeys(rules, 2 * n)}


@pytest.mark.parametrize(("pilot", "n"), [(False, 24), (True, 4)])
def test_vary_calibrations_before_and_after_each_target(pilot, n):
    margins = defaultdict(Counter)
    scan_policies = Counter()
    for row in xrd_panel.build(pilot):
        entries, scans, active, answer = _observations(row["messages"][1]["content"])
        observations = []
        for i, pos in enumerate(scans):
            channel = entries[pos][-2]
            offsets = [j for j, e in enumerate(entries) if e[:2] == ["CAL", channel]]
            same_channel = [j for j, e in enumerate(entries) if e[0] == "SCAN" and e[-2] == channel]
            observed = [int(entries[max(j for j in offsets if j < s)][-1]) for s in same_channel]
            assert len(observed) == len(set(observed)) == 2
            observations.append(observed)
            if not row["causal"] and not row["distractor"]:
                role = ("first", "second")[i] == row["causal_scan"]
                margins[role, "before"][offsets.index(active[i])] += 1
                margins[role, "after"][offsets[::-1].index(active[i])] += 1
        raw = int(entries[scans[1]][-1]) - int(entries[scans[0]][-1])
        for left, right in product((0, 1), repeat=2):
            delta = raw + observations[0][left] - observations[1][right]
            scan_policies[left, right] += int(bool(delta) and (delta < 0) == (answer == "INCREASE"))
    assert len(margins) == 4
    for counts in margins.values():
        assert set(counts) == {1, 2, 3}
        assert max(counts.values()) - min(counts.values()) <= 1
    sweep = xrd_panel.ordinal_summary(pilot)
    assert set(sweep["correct"]) == {f"{side}_{k}" for side in ("first", "last") for k in range(1, 8)}
    assert sweep["correct"]["last_2"] == (12 if pilot else 52)
    assert max(sweep["correct"].values()) <= sweep["best_mixed"]["correct"] <= 3 * n
    assert max(scan_policies.values()) <= 3 * n


@pytest.mark.parametrize(
    ("pilot", "digest"),
    [
        (False, "80c971226365effa6e273e5c3a482f9c74c85e2805b6c56ef8dedf390e4e5abe"),
        (True, "c608bc6dcb49039f675580a09cd97c4b495091de8b85d9276520658ba4695020"),
    ],
)
def test_cli_only_writes_blind_requests(tmp_path, monkeypatch, pilot, digest):
    output = tmp_path / "requests.jsonl"
    args = ["xrd_panel", "--out", str(output)]
    if pilot:
        args.append("--pilot")
    monkeypatch.setattr("sys.argv", args)
    xrd_panel.main()
    assert hashlib.sha256(output.read_bytes()).hexdigest() == digest
    assert digest not in REJECTED_V1
    rows = [json.loads(s) for s in output.read_text().splitlines()]
    assert rows == xrd_panel.blind_rows(pilot)
    assert [r["item_id"] for r in rows] == sorted(r["item_id"] for r in xrd_panel.build(pilot))
    for r in rows:
        assert set(r) == {"item_id", "messages"} and re.fullmatch(r"[0-9a-f]{24}", r["item_id"])
        system, user = r["messages"]
        assert system == {"role": "system", "content": "You are a helpful assistant."}
        assert set(user) == {"role", "content"} and user["role"] == "user"
        assert user["content"].endswith("Return only INCREASE or DECREASE.")
    with pytest.raises(FileExistsError):
        xrd_panel.main()
