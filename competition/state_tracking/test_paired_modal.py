"""Replay archived requests through the paired path without a GPU or a Modal connection."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
from . import evaluate, modal_app, paired_modal  # noqa: E402

DEV = Path(__file__).parent / "results" / "dev-eval-1"


def test_replay_paired_job(tmp_path, monkeypatch):
    # Modal mounts a local snapshot. An absent directory would be treated as a Hub ID.
    snapshot = tmp_path / "snapshots" / modal_app.RELEASE_SNAPSHOT.name
    assert snapshot.name == evaluate.release_of_recipe()[1]
    snapshot.mkdir(parents=True)
    monkeypatch.setattr(modal_app, "RELEASE_SNAPSHOT", snapshot)
    checkpoint = tmp_path / "checkpoints" / paired_modal.ADAPTER
    checkpoint.mkdir(parents=True)
    for key, name in (("WEIGHTS", evaluate.ADAPTER_WEIGHTS), ("CONFIG", evaluate.ADAPTER_CONFIG)):
        (checkpoint / name).write_bytes(name.encode())
        monkeypatch.setattr(paired_modal, key, hashlib.sha256(name.encode()).hexdigest())
    paired_modal.check_inputs(checkpoint)
    with monkeypatch.context() as bad:
        bad.setattr(paired_modal, "CONFIG", "0" * 64)
        with pytest.raises(ValueError, match="adapter_config"):
            paired_modal.check_inputs(checkpoint)

    seen = []

    def replay(model, adapter, **kwargs):
        assert kwargs == {"temperature": 0.7, "max_tokens": 768, "extra": {"reasoning_effort": "minimal"}}
        assert model == str(modal_app.RELEASE_SNAPSHOT)
        if adapter:
            assert adapter == str(checkpoint)
        arm = "e-grpo-1" if adapter else "release"
        seen.append(arm)
        archive = {}
        for suffix in ("", "-s12"):
            for row in evaluate.load(str(DEV / (arm + suffix) / "replies.jsonl")):
                archive[row["item_id"], row["seed"]] = row
        return lambda item, seed: archive[item["item_id"], seed]

    original = modal_app.subprocess.run

    def run(command, **kwargs):
        if command[2] != "competition.state_tracking.evaluate":
            assert command[2] == "competition.state_tracking.compare"
            return original([sys.executable, *command[1:]], **kwargs)
        with monkeypatch.context() as cli:
            cli.setattr(sys, "argv", command[2:])
            evaluate.main()

    monkeypatch.setitem(
        sys.modules,
        "competition.role_conflict.local_model",
        SimpleNamespace(EFFORT_FIELD="reasoning_effort", build_local_responder=replay),
    )
    monkeypatch.setattr(modal_app.subprocess, "run", run)
    for module in (modal_app, paired_modal):
        monkeypatch.setattr(module, "PROJECT", tmp_path)
        monkeypatch.setattr(module, "volume", SimpleNamespace(commit=lambda: None))
    monkeypatch.setattr(modal_app, "_prepare", lambda: None)
    monkeypatch.setattr(paired_modal, "verify_host", lambda: None)
    monkeypatch.setattr(paired_modal.os, "chdir", lambda folder: None)
    paired_modal.measure.local("a" * 40)
    out = tmp_path / "evals" / paired_modal.LABEL
    assert (out / "finished.json").exists()
    result = json.loads((out / "compare.json").read_text())
    assert result["both_graded"] == 180
    assert result["difference"] == pytest.approx(0.20499131944444446)
    assert result["interval"] == pytest.approx([0.1696976273148148, 0.23628472222222222])
    with pytest.raises(FileExistsError):
        paired_modal.measure.local("a" * 40)
    assert seen == ["release", "e-grpo-1"]
