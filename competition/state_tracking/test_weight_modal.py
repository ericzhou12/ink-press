"""CPU rehearsal of the five-arm collector and evidence checks, using synthetic replies."""

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("modal")
pytest.importorskip("numpy")

from . import weight_modal as worker  # noqa: E402
from .weight_audit import FILES, audit  # noqa: E402
from .weight_roster import check, program_key, project, roster  # noqa: E402


def test_distinct_questions():
    items = roster()
    assert check(items) == worker.manifest("roster.json")
    assert all(set(json.loads(line)) == {"item_id", "messages"} for line in project(items).splitlines())
    duplicate = deepcopy(items[0])
    start = duplicate["program"]["start"]
    names = {name: "renamed-" + name for name in start}
    duplicate["query"] = names[duplicate["query"]]
    duplicate["program"]["start"] = {names[name]: n for name, n in start.items()}
    for op in duplicate["program"]["operations"]:
        op["bins"] = [names[name] for name in op["bins"]]
    assert program_key(duplicate) == program_key(items[0])
    items[-1]["program"] = duplicate["program"]
    items[-1]["query"] = duplicate["query"]
    with pytest.raises(ValueError, match="Repeated"):
        check(items)


def save_hashes(out):
    digests = {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in FILES}
    (out / "sha256.json").write_text(json.dumps(digests))


def test_full_rehearsal(tmp_path, monkeypatch):
    revision = "a" * 40
    out = tmp_path / "output"
    items = roster()
    monkeypatch.setattr(worker, "volume", Mock())
    monkeypatch.setattr(worker, "verify_host", Mock())
    monkeypatch.setattr(worker, "prepare", lambda *_: worker.manifest("edits.json"))

    def simulate(args, path, start):
        assert args[args.index("--retries") + 1] == "1"
        assert args[args.index("--max-tokens") + 1] == "768"
        assert Path(args[args.index("--adapter") + 1]).name == path.parent.name
        with path.open("x") as rows:
            for item in items:
                row = {
                    "item_id": item["item_id"],
                    "seed": 0,
                    "error": None,
                    "reasoning": None,
                    "response": item["expected"],
                    "prompt_tokens": 155,
                    "completion_tokens": 100,
                    "seconds": 1,
                    "finish_reason": "stop",
                }
                rows.write(json.dumps(row) + "\n")

    monkeypatch.setattr(worker, "run_arm", simulate)
    worker.measure(revision, time.monotonic(), out, tmp_path, tmp_path / "copies")
    with pytest.raises(FileExistsError):
        worker.measure(revision, time.monotonic(), out, tmp_path, tmp_path / "copies")
    for file in ("job.json", "finished.json"):
        p = out / file
        p.write_text(p.read_text().replace(str(out), str(worker.PROJECT / "evals" / worker.LABEL)))
    save_hashes(out)
    assert not audit(out, revision)["screen_met"]
    with pytest.raises(ValueError, match="revision"):
        audit(out, "b" * 40)
    path = out / "adapters.json"
    path.write_text(path.read_text().replace(worker.manifest("edits.json")["late"]["weights_sha256"], "0" * 64))
    with pytest.raises(ValueError, match="evidence"):
        audit(out, revision)
    save_hashes(out)
    with pytest.raises(ValueError, match="weights"):
        audit(out, revision)
