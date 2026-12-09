"""Recount whole sets from the other job layout and direct per-reply records."""

from collections import Counter, defaultdict

import pytest

from .assignment_sets import analyze, complete_sets, group_inputs
from .budgets import CAPS, credit
from .paired_readout import DEV
from .rank_text import ROOT
from .readout import load
from .request_time import layouts


def test_direct_count_and_minimum_credit():
    result = analyze()
    items, jobs = layouts()
    roster = {i["item_id"]: i for i in items}
    for panel in ("one_draw", "three_draws"):
        for arm, row in result[panel].items():
            if panel == "three_draws":
                records = jobs["separate_jobs"][int(arm == "e-grpo-1")].values()
            else:
                source = ROOT / f"rank-direction-1-{arm}" if arm in {"ordinary", "permuted", "reversed"} else DEV / arm
                records = load(source / "replies.jsonl")
            sets = defaultdict(list)
            for reply in records:
                item = roster[reply["item_id"]]
                sets[item["set_id"]].append((item, reply))
            assert len(sets) == 10
            assert all(len(g) == (6 if panel == "one_draw" else 18) for g in sets.values())
            for cap in CAPS:
                assert row["complete"][cap] == sum(
                    all(
                        r["finish_reason"] == "stop"
                        and (r["response"] or "").strip() == i["expected"]
                        and r["completion_tokens"] <= cap
                        for i, r in group
                    )
                    for group in sets.values()
                )
            worst = [min(credit(i, r) for i, r in group) for group in sets.values()]
            assert row["mean_min_credit"] == pytest.approx(sum(worst) / 10)
    assert [r["complete"][384] for r in result["three_draws"].values()] == [1, 9]
    maxima = {k: sorted(n for n in r["maxima"].values() if n) for k, r in result["one_draw"].items()}
    assert len(maxima["ordinary"]) == len(maxima["permuted"]) == 9
    assert (maxima["ordinary"][-1], maxima["permuted"][0], maxima["permuted"][-1]) == (313, 372, 687)


def test_input_classes_from_program_instead_of_text():
    items, jobs = layouts()
    arms = jobs["single_job"]
    _, bounds = group_inputs(items, arms)
    for level, (key, expected) in enumerate(zip(bounds, ((10, 15), (23, 27), (59, 59)), strict=True)):
        bins = defaultdict(Counter)
        for i in items:
            counts = Counter(b for op in i["program"]["operations"] for b in op["bins"])
            size = arms[0][i["item_id"], 0]["prompt_tokens"]
            signature = (i["set_id"], size, tuple(sorted(counts.items())))[: level + 1]
            bins[signature][i["expected"]] += 1
        assert (len(bins), sum(max(c.values()) for c in bins.values())) == expected
        assert bounds[key] == dict(zip(("classes", "best_lookup"), expected, strict=True))
    arms[1][items[0]["item_id"], 2]["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="lengths disagree"):
        group_inputs(items, arms)
    items[0]["messages"][-1]["content"] += " "
    with pytest.raises(ValueError, match="original development"):
        group_inputs(items, arms)


def test_correct_number_at_cutoff_never_counts_and_missing_draw_is_not_a_loss():
    groups = {"set": [{"item_id": "a", "expected": "10"}]}
    row = {"finish_reason": "stop", "response": "10", "completion_tokens": 768}
    rows = {("a", 0): row, ("a", 1): row | {"finish_reason": "length"}}
    assert complete_sets(groups, rows, [0])["complete"][768] == 1
    assert complete_sets(groups, rows, [0, 1])["complete"][768] == 0
    with pytest.raises(KeyError):
        complete_sets(groups, rows, [0, 1, 2])
    rows["a", 1]["error"] = "missing"
    with pytest.raises(ValueError, match="failed"):
        complete_sets(groups, rows, [0, 1])
