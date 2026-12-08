"""Negative controls for offline evidence checks."""

import hashlib
import json
import shutil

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


def test_hosted_control_detects_changed_prompt_cost(tmp_path, monkeypatch):
    folder = tmp_path / "probe-st-2"
    shutil.copytree(checks.RESULTS / folder.name, folder)
    monkeypatch.setattr(checks, "RESULTS", tmp_path)
    checks.verify_prompt_control()
    path = folder / "readout.json"
    report = json.loads(path.read_bytes())
    report["request_1"]["prompt_baseline"]["prompt_tokens_added"] = 0
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Hosted prompt comparison"):
        checks.verify_prompt_control()


def test_effort_control_refuses_different_questions_even_with_matching_ids_and_updated_hash(tmp_path, monkeypatch):
    screen = tmp_path / "effort-screen-2"
    shutil.copytree(checks.RESULTS / screen.name, screen)
    shutil.copytree(checks.RESULTS / "dev-eval-1", tmp_path / "dev-eval-1")
    hosted = checks.RESULTS / "probe-st-2/spread_items.jsonl"
    monkeypatch.setattr(checks, "RESULTS", tmp_path)
    checks.verify_effort_control()
    name = "release-e002/items.jsonl"
    probe, local = checks.load(hosted), checks.load(screen / name)
    assert {row["item_id"] for row in probe} == {row["item_id"] for row in local}

    def sequences(items):
        return {tuple(op["kind"] for op in row["program"]["operations"]) for row in items}

    assert sequences(probe).isdisjoint(sequences(local))
    shutil.copyfile(hosted, screen / name)
    path = screen / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["sha256"][name] = hashlib.sha256(hosted.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unexpected roster"):
        checks.verify_effort_control()
