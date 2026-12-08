"""Exercise the short evaluation command on archived replies. No GPU, model files or credentials."""

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from . import evaluate
from . import rehearsal_audit as check
from .export_replay import compare_export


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


@pytest.fixture
def exported(replay):
    """Simulate the output of a local reload with the adapter's archived responses."""
    folder = replay / "merged"
    folder.mkdir()
    for name in ("items.jsonl", "replies.jsonl"):
        (folder / name).write_bytes((replay / "adapter" / name).read_bytes())
    report = json.loads((replay / "release/report.json").read_bytes())
    report.update(model="/scratch/export", model_revision=None)
    report.update(evaluate.build_report(check.load(folder / "items.jsonl"), check.load(folder / "replies.jsonl"), [0]))
    (folder / "report.json").write_text(json.dumps(report))
    return folder


def test_export_drift_is_reported_per_question(exported):
    result = compare_export(exported.parent, exported, "/scratch/export")
    assert result["correct"] == [6, 6] and result["generated_tokens"] == [1300, 1300]
    assert all(not p["changed_fields"] for p in result["pairs"])
    rows = check.load(exported / "replies.jsonl")
    old = rows[0]["completion_tokens"]
    rows[0].update(response=None, finish_reason="length", completion_tokens=768)
    rows[1]["reasoning"] = "different"
    (exported / "replies.jsonl").write_text(evaluate.dump(rows))
    path = exported / "report.json"
    report = json.loads(path.read_bytes())
    report.update(evaluate.build_report(check.load(exported / "items.jsonl"), rows, [0]))
    path.write_text(json.dumps(report))
    result = compare_export(exported.parent, exported, "/scratch/export")
    assert result["correct"] == [6, 5] and result["correct_to_wrong"] == 1 and result["wrong_to_correct"] == 0
    assert result["generated_tokens"] == [1300, 1300 + 768 - old]
    assert result["cutoffs"] == [0, 1]
    assert result["pairs"][1]["changed_fields"] == ["reasoning"]


@pytest.mark.parametrize("change", ["model", "adapter", "revision", "score", "prompt", "order", "partial", "roster"])
def test_export_rejects_incomparable_runs(exported, change):
    path = exported / "report.json"
    report = json.loads(path.read_bytes())
    rows = check.load(exported / "replies.jsonl")
    if change == "model":
        report["model"] = "/scratch/something-else"
    elif change == "adapter":
        report["adapter"] = "/scratch/double-apply"
    elif change == "revision":
        del report["model_revision"]
    elif change == "score":
        report["mean_credit"] = 0
    elif change == "prompt":
        rows[0]["prompt_tokens"] += 1
    elif change == "order":
        rows.reverse()
    elif change == "partial":
        rows.pop()
    else:
        (exported / "items.jsonl").write_bytes(b"")
    path.write_text(json.dumps(report))
    (exported / "replies.jsonl").write_text(evaluate.dump(rows))
    with pytest.raises(ValueError):
        compare_export(exported.parent, exported, "/scratch/export")
