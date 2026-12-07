"""Test the offline code benchmark check on a synthetic source and two fake arms."""

import hashlib
import json

import pytest

from . import verify_crux as audit


def save(path, value):
    data = (
        json.dumps(value, indent=2) + "\n"
        if isinstance(value, dict)
        else "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in value)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode())
    return hashlib.sha256(data.encode()).hexdigest()


def test_bad_source_rejected_before_parsing(tmp_path):
    source = tmp_path / "invalid"
    source.write_bytes(b"not JSON")
    with pytest.raises(ValueError, match="Checksum"):
        audit.verify(source)


def test_verify_in_memory_and_reject_changes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    records = [{"id": f"sample_{n}", "code": "raise RuntimeError()", "input": "0", "output": "42"} for n in range(800)]
    source = tmp_path / "source.jsonl"
    monkeypatch.setattr(audit, "SOURCE_SHA256", save(source, records))
    inputs, key, selection = audit.build_roster(records, run="crux-o-2")
    hashes = {
        "inputs.jsonl": save(tmp_path / "inputs.jsonl", inputs),
        "selection.jsonl": save(tmp_path / "selection.jsonl", selection),
        "key.jsonl": hashlib.sha256(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in key).encode()
        ).hexdigest(),
    }
    monkeypatch.setattr(audit, "COMMITMENT", save(tmp_path / "selection.json", {"sha256": hashes}))
    files = {name: f"{name}/replies.jsonl" for name in audit.ARMS}
    replies = {}
    meta = {"inputs_sha256": hashes["inputs.jsonl"], "arms": {}, "sha256": {}}
    for arm, name in files.items():
        replies[arm] = [
            {
                "item_id": row["item_id"],
                "response": "42",
                "seed": 0,
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "finish_reason": "stop",
                "attempts": None,
                "error": None,
            }
            for row in inputs
        ]
        meta["arms"][arm] = {"status": "completed", "replies": 64, "failed_requests": 0, "cut_off_at_the_limit": 0}
        meta["sha256"][name] = save(tmp_path / name, replies[arm])
    monkeypatch.setattr(audit, "MANIFEST", save(tmp_path / "manifest.json", meta))
    report = audit.evaluate(key, replies) | {"raw_files": files, "manifest_sha256": audit.MANIFEST}
    save(tmp_path / "readout.json", report)
    audit.verify(source)
    assert not (tmp_path / "key.jsonl").exists()
    assert not capsys.readouterr().out
    save(tmp_path / "readout.json", {})
    with pytest.raises(ValueError, match="differ"):
        audit.verify(source)
    save(tmp_path / files["grpo"], replies["grpo"][:-1])
    with pytest.raises(ValueError, match="Checksum"):
        audit.verify(source)
