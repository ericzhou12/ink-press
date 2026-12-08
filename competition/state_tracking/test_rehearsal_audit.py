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

    name, revision = evaluate.release_of_recipe()
    monkeypatch.setattr(evaluate, "fetch_snapshot", lambda repo_id, commit: f"/snapshots/{repo_id}/{commit}")

    def responder(model, adapter, **kwargs):
        assert model == f"/snapshots/{name}/{revision}", "both arms load the release at the recipe's pinned commit"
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


@pytest.mark.parametrize("arms", [("release",), ("adapter",), ("release", "adapter")])
@pytest.mark.parametrize("revision", [None, "main", "0" * 40])
def test_rehearsal_requires_the_recipe_revision_even_when_arms_agree(replay, arms, revision):
    for arm in arms:
        path = replay / arm / "report.json"
        report = json.loads(path.read_bytes())
        if revision is None:
            del report["model_revision"]
        else:
            report["model_revision"] = revision
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="pinned Hub model"):
        check.audit(replay)


def test_adapter_pins_match_original_mit_bundle():
    manifest = check.DEV.parent / "gym-transfer-1/mit-bundle.sha256"
    pairs = [line.split() for line in manifest.read_text().splitlines()]
    original = {path.removeprefix("adapter/"): digest for digest, path in pairs if path.startswith("adapter/")}
    assert len(original) == 6
    assert original == check.ADAPTER | check.PROCESSOR


@pytest.mark.parametrize("change", ["missing", "weights", "processor", "template", "extra", "directory"])
def test_preflight_checks_all_inference_files(tmp_path, monkeypatch, change):
    for pins in (check.ADAPTER, check.PROCESSOR):
        for name in pins:
            (tmp_path / name).write_bytes(name.encode())
            monkeypatch.setitem(pins, name, hashlib.sha256(name.encode()).hexdigest())
    (tmp_path / "README.md").write_text("Model card")
    assert len(check.check_adapter(tmp_path)) == 6
    if change == "missing":
        (tmp_path / "processor_config.json").unlink()
    elif change == "directory":
        (tmp_path / "tokenizer.json").unlink()
        (tmp_path / "tokenizer.json").mkdir()
    else:
        path = {
            "weights": "adapter_model.safetensors",
            "processor": "tokenizer_config.json",
            "template": "chat_template.jinja",
            "extra": "config.json",
        }[change]
        (tmp_path / path).write_text("different")
    with pytest.raises(ValueError):
        check.check_adapter(tmp_path)
