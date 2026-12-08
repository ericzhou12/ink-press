"""Exercise the short evaluation command on archived replies. No GPU, model files or credentials."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from . import evaluate
from . import rehearsal_audit as check


@pytest.fixture
def replay(tmp_path, monkeypatch):
    folder = tmp_path / "fixture"
    folder.mkdir()
    pins = {}
    for name in check.ADAPTER:
        (folder / name).write_bytes(name.encode())
        pins[name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(check, "ADAPTER", pins)

    def responder(model, adapter, **kwargs):
        assert model == "thinkingmachines/Inkling-2-Mini"
        assert adapter in (None, str(folder))
        assert kwargs == {"max_tokens": 768, "temperature": 0.7, "extra": {"reasoning_effort": "minimal"}}
        arm = "e-grpo-1" if adapter else "release"
        rows = evaluate.load(check.DEV / arm / "replies.jsonl")
        lookup = {(r["item_id"], r["seed"]): r for r in rows}
        return lambda item, seed: lookup[item["item_id"], seed]

    monkeypatch.setitem(
        sys.modules,
        "competition.role_conflict.local_model",
        SimpleNamespace(EFFORT_FIELD="reasoning_effort", build_local_responder=responder),
    )
    for arm in ("release", "adapter"):
        args = [
            "evaluate",
            "--split",
            "dev",
            "--n-sets",
            "1",
            "--seeds",
            "0",
            "--out",
            str(tmp_path / arm),
            "--expect-sha256",
            check.ROSTER,
        ]
        if arm == "adapter":
            args += [
                "--adapter",
                str(folder),
                "--expect-adapter-sha256",
                pins[evaluate.ADAPTER_WEIGHTS],
                "--expect-adapter-config-sha256",
                pins[evaluate.ADAPTER_CONFIG],
            ]
        monkeypatch.setattr(sys, "argv", args)
        evaluate.main()
    return tmp_path


def test_six_item_replay(replay):
    result = check.audit(replay)
    for name, correct, tokens, cutoffs in (("release", 5, 2667, 1), ("adapter", 6, 1300, 0)):
        assert result[name] == {
            "correct": correct,
            "generated_tokens": tokens,
            "cutoffs": cutoffs,
            "differences_from_archive": dict.fromkeys(check.FIELDS, 0),
        }


@pytest.mark.parametrize("change", ["missing", "roster", "weights", "report", "model"])
def test_reject_partial_or_inconsistent_run(replay, change):
    folder = replay / "adapter"
    path = folder / "report.json"
    data = json.loads(path.read_text())
    if change == "missing":
        p = folder / "replies.jsonl"
        p.write_text("\n".join(p.read_text().splitlines()[:-1]) + "\n")
    elif change == "roster":
        (folder / "items.jsonl").write_bytes(b"")
    elif change == "weights":
        data["generated"]["sha256 of adapter_model.safetensors"] = "a" * 64
    elif change == "report":
        data["right"] = 0
    else:
        data["model"] = "different"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check.audit(replay)


def test_surface_sampling_drift_without_claiming_reproduction(replay):
    path = replay / "release/replies.jsonl"
    rows = evaluate.load(path)
    rows[0]["reasoning"] = "changed"
    path.write_text(evaluate.dump(rows))
    assert check.audit(replay)["release"]["differences_from_archive"]["reasoning"] == 1
