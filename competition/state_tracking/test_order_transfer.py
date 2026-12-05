import hashlib
import json
from collections import defaultdict

import pytest

from competition.state_tracking.order_transfer import checked_roster, make_roster, save_roster, score


def test_only_the_relevant_amendment_changes_each_triplets_answer():
    inputs, keys = make_roster(3, "dev", 13)
    reserved, _ = make_roster(3, "reserved", 13)
    prompts = {row["item_id"]: row["messages"][0]["content"] for row in inputs}
    assert prompts.keys().isdisjoint(row["item_id"] for row in reserved)
    assert all(set(row) == {"item_id", "messages"} for row in inputs)

    grouped = defaultdict(dict)
    for row in keys:
        grouped[row["set_id"]][row["variant"]] = row
    for triplet in grouped.values():
        original = triplet["original"]
        assert original["expected"] == triplet["irrelevant_edit"]["expected"]
        assert original["expected"] != triplet["relevant_edit"]["expected"]
        before = prompts[original["item_id"]].splitlines()
        for variant in ("relevant_edit", "irrelevant_edit"):
            after = prompts[triplet[variant]["item_id"]].splitlines()
            edits = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
            assert len(edits) == 1 and all("revised to a total of" in line for line in edits[0])


def responses(key):
    return [
        {
            "item_id": row["item_id"],
            "seed": 0,
            "response": row["expected"],
            "error": None,
            "finish_reason": "stop",
            "completion_tokens": 200,
            "seconds": 1.0,
        }
        for row in key
    ]


def test_copying_original_numbers_in_fresh_triplets_fails_the_joint_score():
    _, key = make_roster(1, "dev", 5)
    replies = responses(key)
    originals = {row["set_id"]: row["expected"] for row in key if row["variant"] == "original"}
    for row, reply in zip(key, replies, strict=True):
        reply["response"] = originals[row["set_id"]]
    report = score(key, replies, 0)
    assert report["by_variant"]["irrelevant_edit"]["correct"] == 4
    assert report["by_variant"]["relevant_edit"]["correct"] == 0
    assert report["triplets"]["correct"] == 0
    assert report["completed_within_tokens"][128]["rate"] == 0
    assert report["completed_within_tokens"][256]["number_correct_within_cap"] == 8
    assert report["completed_within_tokens"][256]["triplet_rate"] == 0


def test_cutoffs_count_as_failures_and_missing_replies_leave_totals_incomplete():
    _, key = make_roster(1, "dev", 7)
    replies = responses(key)
    replies[0]["finish_reason"] = "length"
    complete = score(key, replies, 0)
    assert complete["triplets"]["available"] == 4
    assert complete["triplets"]["correct"] == 3
    assert complete["token_counts"]["total_recorded"] == 2400
    assert complete["timings"]["total_seconds"] == 12
    assert complete["completed_within_tokens"][256]["triplet_rate"] == 0.75

    incomplete = score(key, replies[1:], 0)
    assert incomplete["reply_status"]["missing_row"] == 1
    assert incomplete["triplets"]["available"] == 3
    assert incomplete["triplets"]["accuracy"] is None
    assert incomplete["completed_within_tokens"][256]["rate"] is None
    with pytest.raises(ValueError, match="duplicate"):
        score(key, [*replies, replies[0]], 0)


def test_roster_rejects_changes_to_key_or_manifest(tmp_path):
    path = tmp_path / "roster"
    save_roster(path, "dev", 15, 1)
    digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
    key = checked_roster(path, digest)
    assert len(key) == 12
    key[0]["expected"] = "99"
    (path / "key.jsonl").write_text("".join(json.dumps(row) + "\n" for row in key))
    with pytest.raises(ValueError, match="key.jsonl"):
        checked_roster(path, digest)
    with pytest.raises(ValueError, match="manifest"):
        checked_roster(path, "0" * 64)
