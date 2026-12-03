"""Synthetic unit tests. No sealed questions, gold data or model calls are used."""

import hashlib

import pytest

from .sealed_transfer import score


def toy_runs(seeds=(0,)):
    key, replies = [], []
    for relation in ("same", "switch"):
        for number in range(2):
            pair_id = f"toy-{relation}-{number}"
            for condition in ("anchor", "selected-first", "background-first"):
                for member in (0, 1):
                    base_id = f"{pair_id}/member-{member}"
                    item_id = hashlib.sha256(f"{base_id}/{condition}".encode()).hexdigest()
                    answer = "up" if member == 0 or relation == "same" else "down"
                    key.append(
                        {
                            "pair_id": pair_id,
                            "base_id": base_id,
                            "prompt_sha256": item_id,
                            "condition": condition,
                            "relation": relation,
                            "expected": answer,
                        }
                    )
                    for seed in seeds:
                        replies.append(
                            {
                                "item_id": item_id,
                                "seed": seed,
                                "response": answer,
                                "finish_reason": "stop",
                                "error": None,
                            }
                        )
    return key, replies


def background_member(key):
    return next(r["prompt_sha256"] for r in key if r["condition"] == "background-first" and r["relation"] == "switch")


def test_every_style_has_two_jointly_correct_pairs_in_each_relation():
    key, rows = toy_runs()
    result = score(key, rows, list(reversed(rows)))["by_seed"]["0"]
    for relation in ("same", "switch"):
        for condition in ("anchor", "selected_first", "background_first"):
            cell = result["cells"][relation][condition]
            assert cell["expected"] == cell["matched"] == 2
            assert cell["reference_correct"] == cell["candidate_correct"] == 2
            assert cell["candidate_minus_reference"] == 0
        assert result["wording_gap"][relation]["candidate"]["selected_minus_background"] == 0


@pytest.mark.parametrize("damage", ["missing", "error", "missing_finish"])
def test_incomplete_candidate_pair_withholds_affected_estimates(damage):
    key, reference = toy_runs()
    item_id = background_member(key)
    candidate = [row.copy() for row in reference]
    if damage == "missing":
        candidate = [row for row in candidate if row["item_id"] != item_id]
    else:
        row = next(row for row in candidate if row["item_id"] == item_id)
        if damage == "error":
            row.update(error="toy transport error", response=None, finish_reason=None)
        else:
            row["finish_reason"] = None
    result = score(key, reference, candidate)["by_seed"]["0"]
    cell = result["cells"]["switch"]["background_first"]
    assert cell["expected"] == 2 and cell["matched"] == 1
    assert cell["candidate_minus_reference"] is None
    assert result["wording_gap"]["switch"]["candidate"]["selected_minus_background"] is None
    assert result["cells"]["same"]["background_first"]["matched"] == 2


def test_capped_gold_reply_fails_only_its_own_seed_and_member_pair():
    key, reference = toy_runs(seeds=(0, 1))
    candidate = [row.copy() for row in reference]
    item_id = background_member(key)
    next(row for row in candidate if (row["item_id"], row["seed"]) == (item_id, 1))["finish_reason"] = "length"
    runs = score(key, reference, candidate, seeds=(0, 1))["by_seed"]
    affected = runs["1"]["cells"]["switch"]["background_first"]
    assert affected["matched"] == affected["reference_correct"] == 2
    assert affected["candidate_correct"] == 1 and affected["candidate_minus_reference"] == -0.5
    assert runs["1"]["wording_gap"]["switch"]["candidate"]["selected_minus_background"] == 0.5
    assert runs["0"]["cells"]["switch"]["background_first"]["candidate_minus_reference"] == 0
    assert runs["0"]["wording_gap"]["switch"]["candidate"]["selected_minus_background"] == 0


def test_missing_reference_keeps_the_candidates_independently_measured_wording_gap():
    key, reference = toy_runs()
    candidate = [row.copy() for row in reference]
    missing_id = background_member(key)
    reference = [row for row in reference if row["item_id"] != missing_id]
    selected_id = next(
        row["prompt_sha256"] for row in key if row["condition"] == "selected-first" and row["relation"] == "switch"
    )
    next(row for row in candidate if row["item_id"] == selected_id)["response"] = "wrong"
    result = score(key, reference, candidate)["by_seed"]["0"]
    assert result["cells"]["switch"]["background_first"]["candidate_minus_reference"] is None
    assert result["wording_gap"]["switch"]["reference"]["selected_minus_background"] is None
    assert result["wording_gap"]["switch"]["candidate"]["selected_minus_background"] == -0.5


@pytest.mark.parametrize("damage", ["duplicate_gold", "duplicate_reply", "unknown_reply", "unknown_seed"])
def test_ambiguous_or_unplanned_join_keys_are_rejected(damage):
    key, reference = toy_runs()
    candidate = [row.copy() for row in reference]
    if damage == "duplicate_gold":
        key.append(key[0].copy())
    elif damage == "duplicate_reply":
        candidate.append(candidate[0].copy())
    elif damage == "unknown_reply":
        candidate[0]["item_id"] = "unknown-toy-item"
    else:
        candidate[0]["seed"] = 2
    with pytest.raises(ValueError):
        score(key, reference, candidate)
