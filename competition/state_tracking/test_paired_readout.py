"""Offline checks only. Temporary fixtures replay the four old jobs, never the new worker's files."""

import hashlib
import json

import pytest

from . import paired_readout as audit


def test_full_replay_and_tampering(tmp_path):
    prior = json.loads((audit.DEV / "readout-three-seeds.json").read_text())
    job = {"revision": audit.SOURCE, "label": "paired-dev-1", "hardware": "H200", "timeout": 29000}
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "finished.json").write_text(json.dumps(job | {"elapsed_seconds": 1}))
    items = audit.load(audit.DEV / "release/items.jsonl")
    pairs = []
    for arm, name in audit.ARMS.items():
        path = tmp_path / arm
        path.mkdir()
        (path / "items.jsonl").write_bytes((audit.DEV / name / "items.jsonl").read_bytes())
        indexed, settings = audit.reference(name, items)
        rows = list(reversed(indexed.values()))
        for row in rows:
            row["seconds"] += 1
        pairs.append(rows)
        (path / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        report = settings | {"seeds": audit.SEEDS} | audit.build_report(items, rows, audit.SEEDS)
        (path / "report.json").write_text(json.dumps(report))
    compare = audit.paired_credit_difference(items, *pairs, audit.SEEDS)
    (tmp_path / "compare.json").write_text(json.dumps(compare))
    hashes = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in audit.FILES}
    (tmp_path / "sha256.json").write_text(json.dumps(hashes))
    result = audit.audit(tmp_path)
    assert result["pooled"]["gains"] == 3
    assert result["pooled"]["losses"] == 1
    assert result["pooled"]["shorter"] == 180
    for arm, name in audit.ARMS.items():
        assert result["matches_prior_by_field"][arm]["all_fields"] == 180
        assert result["pooled"][arm]["right_count"] == prior["models"][name]["right_count"]
        assert result["pooled"][arm]["mean_credit"] == pytest.approx(prior["models"][name]["mean_credit"])
        for seed in audit.SEEDS:
            expected = prior["models"][name]["by_seed"][str(seed)]
            assert result["by_seed"][seed][arm]["right_count"] == expected["right"]
            assert result["by_seed"][seed][arm]["mean_credit"] == pytest.approx(expected["mean_credit"])
    assert (
        result["pooled"]["paired"]["interval"]
        == prior["e-grpo-1 minus release, paired credit"]["all seeds"]["interval"]
    )
    (tmp_path / "compare.json").write_text("{}")
    with pytest.raises(ValueError, match="Unverified file"):
        audit.audit(tmp_path)
    report["adapter"] = None
    (path / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Different weights"):
        audit.read_arm(tmp_path, "adapter", items)


def test_missing_duplicate_and_invalid_requests():
    items = [{"item_id": "one", "expected": "7", "set_id": "a", "length": 12}]
    first = {
        "item_id": "one",
        "seed": 0,
        "response": "7",
        "reasoning": None,
        "error": None,
        "finish_reason": "stop",
        "prompt_tokens": 20,
        "completion_tokens": 768,
        "seconds": 1.0,
    }
    rows = [first | {"seed": s} for s in audit.SEEDS]
    with pytest.raises(ValueError, match="Missing"):
        audit.index_rows(items, rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        audit.index_rows(items, rows + [first])
    for invalid in (
        {"seed": False},
        {"seed": 3},
        {"error": "failed"},
        {"completion_tokens": 769},
        {"seconds": float("nan")},
        {"prompt_tokens": 2.5},
        {"finish_reason": None},
    ):
        with pytest.raises(ValueError):
            audit.index_rows(items, [first | invalid, *rows[1:]])
    release = audit.index_rows(items, rows)
    adapter = audit.index_rows(items, [first | {"finish_reason": "length"}, *rows[1:]])
    result = audit.summarize(items, {"release": release, "adapter": adapter}, audit.SEEDS)
    assert result["losses"] == 1
    assert result["adapter"]["cut_off"] == 1
    assert result["release"]["right_count"] == 3
    assert result["paired"]["difference"] == 0
