"""Negative controls for offline evidence checks."""

import hashlib

import pytest

from . import verify_results as checks


def example(query, target, source, amount):
    return {
        "program": {
            "start": {target: 4, source: 5},
            "operations": [{"kind": "move", "bins": [source, target], "amount": amount}],
        },
        "query": query,
    }


def test_detects_renamed_and_renumbered_programs_but_preserves_query_role():
    train = [example("a", "a", "b", 1)]
    checks.check_splits({"train": train, "dev": [example("y", "x", "y", 2)]})
    with pytest.raises(ValueError, match="train and dev"):
        checks.check_splits({"train": train, "dev": [example("x", "x", "y", 2)]})


def test_long_list_files_require_both_hashes_and_unchanged_replies(tmp_path):
    lines = []
    for name in ("release.jsonl", "adapter.jsonl"):
        data = name.encode()
        (tmp_path / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
    digest = tmp_path / "finished.sha256"
    digest.write_text(lines[0])
    with pytest.raises(ValueError):
        checks.verify_length_files(tmp_path)
    digest.write_text("".join(lines))
    checks.verify_length_files(tmp_path)
    (tmp_path / "adapter.jsonl").write_bytes(b"another reply")
    with pytest.raises(ValueError, match="checksum mismatch"):
        checks.verify_length_files(tmp_path)


def test_altered_report_fails_even_if_scorer_exits_normally(tmp_path, monkeypatch):
    monkeypatch.setattr(checks, "RESULTS", tmp_path)
    (tmp_path / "saved.json").write_text('{"right": 2}\n')
    with pytest.raises(ValueError, match="differs"):
        checks.replay("saved.json", "-c", "print('{}')")
