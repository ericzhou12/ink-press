"""Exercise both paired command paths with the archived replies and a fake anonymous Hub."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import evaluate, reproduce
from . import rehearsal_audit as check

REPO = "example/adapter"
COMMIT = "a" * 40


@pytest.fixture
def run_pair(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    for name in check.ADAPTER | check.PROCESSOR:
        (source / name).write_bytes(name.encode())
        pins = check.ADAPTER if name in check.ADAPTER else check.PROCESSOR
        monkeypatch.setitem(pins, name, hashlib.sha256(name.encode()).hexdigest())

    def download(*, repo_id, revision, filename, token):
        assert (repo_id, revision) == (REPO, COMMIT) and token is False
        return source / filename

    def responder(model, adapter, **kwargs):
        assert model == "base-snapshot"
        assert adapter in (None, str((tmp_path / "out" / "checkpoint").resolve()))
        arm = "adapter" if adapter else "release"
        replies = evaluate.load(check.DEV.parent / "paired-dev-1" / arm / "replies.jsonl")
        lookup = {(r["item_id"], r["seed"]): r for r in replies}
        return lambda item, seed: lookup[item["item_id"], seed]

    def snapshot(repo_id, revision):
        assert (repo_id, revision) == evaluate.release_of_recipe()
        return "base-snapshot"

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    monkeypatch.setitem(
        sys.modules,
        "competition.role_conflict.local_model",
        SimpleNamespace(EFFORT_FIELD="reasoning_effort", build_local_responder=responder),
    )
    monkeypatch.setattr(evaluate, "fetch_snapshot", snapshot)
    # Exercise the real CLI parsers. Keep compare in its own interpreter.
    original = reproduce.subprocess.run

    def run(command, **kwargs):
        if command[2] != "competition.state_tracking.evaluate":
            return original(command, **kwargs)
        assert command[:2] == [sys.executable, "-m"] and kwargs == {"check": True}
        assert os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        monkeypatch.setattr(sys, "argv", command[2:])
        evaluate.main()

    monkeypatch.setattr(reproduce.subprocess, "run", run)
    for key in ("HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY", "PYTHONDONTWRITEBYTECODE"):
        monkeypatch.setenv(key, "0")

    def invoke(*options):
        out = tmp_path / "out"
        monkeypatch.setattr(sys, "argv", ["reproduce", REPO, COMMIT, "--out", str(out), *options])
        reproduce.main()
        return out

    return invoke


@pytest.mark.parametrize("smoke", [False, True])
def test_paired_command(run_pair, smoke):
    root = run_pair("--smoke") if smoke else run_pair()
    result = json.loads((root / "finished.json").read_bytes())
    inputs = json.loads((root / "inputs.json").read_bytes())
    assert result["mode"] == inputs["mode"] == ("smoke" if smoke else "full")
    assert inputs["adapter_revision"] == COMMIT and len(inputs["sha256"]) == 6
    assert result["paired"]["both_graded"] == (6 if smoke else 180)
    assert result["paired"] == json.loads((root / "compare.json").read_bytes())
    if smoke:
        audit = json.loads((root / "audit.json").read_bytes())
        assert [audit[k]["generated_tokens"] for k in ("release", "adapter")] == [2667, 1300]
    else:
        assert result["mean_credit"] == {"release": 0.4959201388888889, "adapter": 0.7009114583333333}
        assert result["paired"]["difference"] == pytest.approx(0.20499131944444446)
        assert not (root / "audit.json").exists()
    with pytest.raises(FileExistsError):
        run_pair()


def test_wrong_processor_stops_before_inference(run_pair, tmp_path):
    (tmp_path / "source" / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="tokenizer.json"):
        run_pair()
    assert not (tmp_path / "out" / "release").exists()


@pytest.mark.parametrize(
    "args", [(REPO, "main"), ("../other", COMMIT), (REPO, COMMIT, "--out", str(Path(__file__).parent))]
)
def test_invalid_invocation_stops_before_download(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["reproduce", *args])
    with pytest.raises(SystemExit, match="2"):
        reproduce.main()
