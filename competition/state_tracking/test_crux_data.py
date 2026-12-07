"""Check CRUXEval roster selection, data separation and file integrity on synthetic examples."""

import hashlib
import json
from pathlib import Path

import pytest

from . import crux_data


@pytest.fixture
def records():
    return [
        {
            "code": "def f(a, b):\n    return a + b",
            "input": "1, 2",
            "output": "'PRIVATE_KEY_VALUE'",
            "id": f"sample_{i}",
        }
        for i in range(800)
    ]


def test_fixed_unfiltered_selection_and_separation(records):
    inputs, key, selection = crux_data.build_roster(records)
    assert (inputs, key, selection) == crux_data.build_roster(records[::-1])
    ids = [row["item_id"] for row in inputs]
    assert len(set(ids)) == len(ids) == 32
    assert ids[:3] == ["sample_90", "sample_8", "sample_604"]
    assert ids[-1] == "sample_580"
    assert all(set(row) == {"item_id", "messages"} for row in inputs)
    assert key == [{"item_id": uid, "expected": "'PRIVATE_KEY_VALUE'"} for uid in ids]
    assert "PRIVATE_KEY_VALUE" not in json.dumps([inputs, selection])
    assert "print(repr(f(1, 2)))" in inputs[0]["messages"][1]["content"]
    for request, entry in zip(inputs, selection, strict=True):
        canonical = json.dumps(request["messages"], separators=(",", ":"), sort_keys=True).encode()
        assert entry == {"item_id": request["item_id"], "request_sha256": hashlib.sha256(canonical).hexdigest()}
    records[90]["output"] = "False"
    assert crux_data.build_roster(records)[0] == inputs


def test_duplicate_or_missing_id_rejected(records):
    with pytest.raises(ValueError, match="800"):
        crux_data.build_roster(records[:-1])
    records[-1] = records[0]
    with pytest.raises(ValueError, match="800"):
        crux_data.build_roster(records)


def test_checksum_precedes_parsing_and_existing_roster_is_protected(records, tmp_path, monkeypatch):
    source = tmp_path / "source.jsonl"
    out = tmp_path / "out"
    source.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        crux_data.prepare(source, out)
    assert not out.exists()
    source.write_text("".join(json.dumps(record) + "\n" for record in records))
    monkeypatch.setattr(crux_data, "SOURCE_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    crux_data.prepare(source, out)
    expected = crux_data.build_roster(records)
    for name, rows in zip(("inputs", "key", "selection"), expected, strict=True):
        assert list(map(json.loads, (out / f"{name}.jsonl").read_bytes().splitlines())) == rows
    (out / "inputs.jsonl").unlink()
    with pytest.raises(FileExistsError):
        crux_data.prepare(source, out)
    assert not (out / "inputs.jsonl").exists()


def test_second_run_uses_next_64_ids_without_changing_the_first(records):
    first = crux_data.build_roster(records)
    assert first == crux_data.build_roster(records, run="crux-o-1")
    second = crux_data.build_roster(records[::-1], run="crux-o-2")
    ordered = sorted(
        (r["id"] for r in records), key=lambda uid: hashlib.sha256(f"crux-o-1/{uid}".encode()).hexdigest()
    )
    assert ordered[32] == "sample_96" and ordered[95] == "sample_699"
    for original, followup in zip(first, second, strict=True):
        assert [r["item_id"] for r in original] == ordered[:32]
        assert [r["item_id"] for r in followup] == ordered[32:96]
    with pytest.raises(ValueError, match="Unknown CRUXEval run"):
        crux_data.build_roster(records, run="another-window")


def test_committed_selections_are_disjoint_and_pinned():
    root = Path(__file__).parent / "results"
    seen_ids, seen_prompts = set(), set()
    for name, size, digest in (
        ("crux-o-1", 32, "b3cea95738a092c60c243077f780f73a60aaf7b56f8d89015a32f0ca9d5149ca"),
        ("crux-o-2", 64, "339f211200c1e92fcbb1ea8227aac8be7ba4f0b8918f5963fce40aeb574474a3"),
    ):
        data = (root / name / "selection.jsonl").read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        rows = list(map(json.loads, data.splitlines()))
        assert len(rows) == size
        for row in rows:
            assert row["item_id"] not in seen_ids and row["request_sha256"] not in seen_prompts
            seen_ids.add(row["item_id"])
            seen_prompts.add(row["request_sha256"])
