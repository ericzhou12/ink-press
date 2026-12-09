"""Verify the English-based recount using the generator's original programs, without exporting answers."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from . import two_sources, weight_roster
from .gym_transfer_worker import unique_object
from .panel_worker import TWO_SOURCES

ROOT = Path(__file__).parent / "results/two-sources-1"


def read(data):
    return json.loads(data, object_pairs_hook=unique_object)


def test_two_sources_against_registered_programs():
    rows = two_sources.build()
    receipt = read((ROOT / "receipt.json").read_bytes())
    reference = read((ROOT / "independent_recount.json").read_bytes())
    assert hashlib.sha256(weight_roster.project(rows)).hexdigest() == receipt["inputs_sha256"] == TWO_SOURCES.digest
    panels = {}
    pins = {}
    for arm, file in (("release", "release.jsonl"), ("adapter", "grpo.jsonl")):
        blob = (ROOT / "grader" / file).read_bytes()
        pins[arm] = hashlib.sha256(blob).hexdigest()
        assert pins[arm] == receipt["grader_sha256"][file]
        panels[arm] = [read(line) for line in blob.splitlines()]
    assert len(rows) == receipt["pairs"] == 80
    programs = {}
    for row, a, b in zip(rows, *panels.values(), strict=True):
        steps = row["messages"][1]["content"].splitlines()[1:13]
        text = "\n".join(step.removeprefix(f"{n}. ") for n, step in enumerate(steps, 1))
        program = hashlib.sha256(text.encode()).hexdigest()[:12]
        assert programs.setdefault(row["block"], program) == program
        assert a["prompt_tokens"] == b["prompt_tokens"] > 0
        for reply in (a, b):
            assert reply["item_id"] == row["item_id"] and reply["seed"] == 0
            assert reply["error"] is None and reply["malformed"] is False
            assert 1 <= reply["completion_tokens"] <= 768
            if reply["finish_reason"] == "length":
                assert reply["completion_tokens"] == 768
            else:
                assert reply["finish_reason"] == "stop" and reply["response"].strip() == row["expected"]
    assert len(set(programs.values())) == len(programs) == 10
    # Every normal stop matched exactly above. A query is solved iff none of its four replies cut off.
    totals = {"run": "TWO-SOURCES-1", "programs": 10, "requests": 80, "replies_sha256": pins}
    contributions = Counter(dict.fromkeys(programs.values(), 0))
    for sources, label in ((1, "one_source"), (2, "two_sources")):
        ids = [i for i, r in enumerate(rows) if r["sources"] == sources]
        assert Counter(rows[i]["block"] for i in ids) == dict.fromkeys(programs, 4)
        group = {"queries": 10, "replies": 40}
        misses = {}
        for name, replies in panels.items():
            cut = [i for i in ids if replies[i]["finish_reason"] == "length"]
            misses[name] = {programs[rows[i]["block"]] for i in cut}
            group[name] = {
                "queries_solved": 10 - len(misses[name]),
                "replies_right": 40 - len(cut),
                "cut_off": len(cut),
                "mean_generated_tokens": sum(replies[i]["completion_tokens"] for i in ids) / 40,
            }
        for winner, loser, sign in (("adapter", "release", 1), ("release", "adapter", -1)):
            exclusive = sorted(misses[loser] - misses[winner])
            group[f"queries_only_{winner}_solved"] = [f"{p}/{label}" for p in exclusive]
            for p in exclusive:
                contributions[p] += sign if sources == 2 else -sign
        both = [i for i in ids if all(panel[i]["finish_reason"] == "stop" for panel in panels.values())]
        x, y = (sum(panel[i]["completion_tokens"] for i in both) for panel in panels.values())
        group["replies_both_right"] = len(both)
        group["token_saving_both_right"] = 1 - y / x
        totals[label] = group
    totals["contrast"] = contributions.total()
    totals["contrast_without_each_program"] = {p: contributions.total() - n for p, n in contributions.items()}
    assert totals == reference
    assert contributions.total() == -1 and Counter(contributions.values()) == {0: 9, -1: 1}

    x, y = ([r["completion_tokens"] for r in arm] for arm in panels.values())
    assert (sum(x), sum(y), max(y)) == (39439, 22746, 700)
    assert sum(a > b for a, b in zip(x, y, strict=True)) == 79
    assert all(a > b for a, b, r in zip(x, y, rows, strict=True) if r["sources"] == 2)
    joint = [i for i, r in enumerate(panels["release"]) if r["finish_reason"] == "stop"]
    assert (len(joint), sum(x[i] for i in joint), sum(y[i] for i in joint)) == (77, 37135, 21914)
    savings = []
    for block in programs:
        kept = [i for i, r in enumerate(rows) if r["block"] != block]
        savings.append(1 - sum(y[i] for i in kept) / sum(x[i] for i in kept))
    assert (min(savings), max(savings)) == pytest.approx((0.40632390295, 0.43480695467))
