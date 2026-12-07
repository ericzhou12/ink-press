"""Entirely synthetic model outputs on the pinned development roster. No model calls."""

import json

import pytest

from . import rank_readout as rr


def synthetic():
    items = rr.load(rr.DEV / "release/items.jsonl")
    arms = {
        arm: [
            {
                "item_id": item["item_id"],
                "seed": 0,
                "response": item["expected"],
                "reasoning": None,
                "finish_reason": "stop",
                "error": None,
                "prompt_tokens": 200,
                "completion_tokens": n,
                "seconds": 1,
            }
            for item in items
        ]
        for arm, n in zip(rr.ARMS, (120, 320, 450), strict=True)
    }
    return items, arms


def test_match_by_item_and_apply_all_three_gates():
    items, arms = synthetic()
    arms["ordinary"][0].update(finish_reason="length", completion_tokens=768)
    arms["reversed"][1].update(response=None, malformed="bad turn")
    arms["permuted"].reverse()
    result = rr.summarize(items, arms)
    assert result["primary_met"]
    assert result["length_increasing_overall"] and result["length_increasing_common_correct"]
    assert result["triplets"] == 60 and result["common_correct"] == 58
    assert result["arms"]["ordinary"]["mean_tokens_common_correct"] == 120
    assert result["arms"]["reversed"]["malformed"] == 1
    primary = result["differences"]["ordinary_minus_permuted"]
    assert primary["net_correct"] == -1
    assert primary["new_cutoffs"] == primary["losses"] == 1
    assert primary["credit"]["difference"] == pytest.approx((59 * 648 - 60 * 448) / (60 * 768))
    assert result["differences"]["ordinary_minus_reversed"]["gains"] == 1
    assert result["differences"]["permuted_minus_reversed"]["removed_cutoffs"] == 0
    arms["ordinary"][1].update(response="invalid")
    result = rr.summarize(items, arms)
    assert not result["primary_met"] and result["primary_checks"] == {
        "positive_lower_endpoint": True,
        "at_most_one_net_loss": False,
        "fewer_tokens": True,
    }


def test_no_signal_or_no_matched_success_is_not_evidence():
    items, arms = synthetic()
    for row in arms["ordinary"]:
        row.update(completion_tokens=320)
    for row in arms["reversed"]:
        row.update(completion_tokens=768, finish_reason="length")
    result = rr.summarize(items, arms)
    assert not result["primary_met"] and not result["primary_checks"]["positive_lower_endpoint"]
    assert not result["length_increasing_overall"]
    assert result["common_correct"] == 0 and result["length_increasing_common_correct"] is None
    assert result["arms"]["permuted"]["mean_tokens_common_correct"] is None
    arms["reversed"][0]["finish_reason"] = "stop"
    result = rr.summarize(items, arms)
    assert result["arms"]["reversed"]["right"] == 1
    assert result["arms"]["reversed"]["mean_credit"] == 0


def test_invalid_triplets_rejected():
    items, arms = synthetic()
    bad = arms["permuted"]
    for change in (
        {"attempts": 2},
        {"attempts": True},
        {"prompt_tokens": 201},
        {"finish_reason": "length"},
        {"seed": False},
        {"seed": 1},
        {"error": "timeout"},
        {"completion_tokens": 0},
        {"malformed": "but has a response"},
    ):
        with pytest.raises(ValueError):
            rr.summarize(items, arms | {"permuted": [bad[0] | change, *bad[1:]]})
    for rows in (bad[:-1], [bad[1], *bad[1:]]):
        with pytest.raises(ValueError):
            rr.summarize(items, arms | {"permuted": rows})


def test_archived_run_and_rejected_changes(tmp_path):
    items, arms = synthetic()
    revision = "c" * 40
    hashes = json.loads((rr.DEV.parent / "rank-direction-1/audit.json").read_text())["sha256"]
    for i, arm in enumerate(rr.ARMS):
        label = f"rank-direction-1-{arm}"
        folder = tmp_path / label
        folder.mkdir()
        job = {"revision": revision, "label": label, "arm": arm, "hardware": "H200", "timeout": rr.TIMEOUTS[arm]}
        settings, command = rr.expected_settings(label)
        record = {
            "revision": revision,
            "arm": arm,
            "training_seed": 2,
            "recipe_sha256": rr.RECIPE_SHA,
            "data_sha256": hashes,
            "rows_sha256": hashes[f"{arm}.jsonl"],
            "validation_sha256": hashes["validation.jsonl"],
            "collection": command,
            "checkpoint_sha256": {
                "adapter_model.safetensors": str(i) * 64,
                "trainer_state.json": "d" * 64,
                "adapter_config.json": "a" * 64,
            },
            "steps": 71,
            "seconds_through_training": 1,
        }
        (folder / "training.json").write_text(json.dumps(record))
        (folder / "job.json").write_text(json.dumps(job))
        (folder / "finished.json").write_text(json.dumps(job | {"elapsed_seconds": 2, "replies": 60}))
        (folder / "report.json").write_text(json.dumps(settings))
        (folder / "items.jsonl").write_bytes((rr.DEV / "release/items.jsonl").read_bytes())
        prompts = [{k: row[k] for k in ("item_id", "messages")} for row in items]
        for file, rows in [("inputs.jsonl", prompts), ("replies.jsonl", arms[arm])]:
            (folder / file).write_text("".join(json.dumps(row) + "\n" for row in rows))

    def seal():
        files = {str(p.relative_to(tmp_path)): rr.digest(p.read_bytes()) for p in tmp_path.glob("*/*")}
        (tmp_path / "sha256.json").write_text(json.dumps(files))

    seal()
    assert rr.audit(tmp_path, revision)["primary_met"]
    with pytest.raises(ValueError, match="worker"):
        rr.audit(tmp_path, "b" * 40)
    (folder / "training.json").write_text(json.dumps(record | {"rows_sha256": hashes["ordinary.jsonl"]}))
    with pytest.raises(ValueError, match="Unverified"):
        rr.audit(tmp_path, revision)
    seal()
    with pytest.raises(ValueError, match="training"):
        rr.audit(tmp_path, revision)
    (folder / "inputs.jsonl").write_text("{}\n")
    seal()
    with pytest.raises(ValueError, match="prompts"):
        rr.audit(tmp_path, revision)
