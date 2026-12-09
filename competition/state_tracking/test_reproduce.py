"""Exercise public preflight and paired commands with archived replies and a fake anonymous Hub."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import evaluate, reproduce, stage_adapter
from . import rehearsal_audit as check

REPO = "example/adapter"
COMMIT = "a" * 40
ARTICLE = "https://huggingface.co/spaces/example/article"


@pytest.fixture
def run_pair(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    for name in check.ADAPTER | check.PROCESSOR:
        (source / name).write_bytes(name.encode())
        pins = check.ADAPTER if name in check.ADAPTER else check.PROCESSOR
        monkeypatch.setitem(pins, name, hashlib.sha256(name.encode()).hexdigest())

    def download(*, repo_id, revision, filename, token, **options):
        assert (repo_id, revision) == (REPO, COMMIT) and token is False
        if "--check-public" in sys.argv:
            assert options == {
                "endpoint": "https://huggingface.co",
                "cache_dir": (tmp_path / "out" / "hub").resolve(),
                "force_download": True,
            }
            assert options["cache_dir"].is_dir()
        else:
            assert not options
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
        # The saved replies retain their request durations. Simulate a clock enclosing both serial arms.
        monkeypatch.setattr(reproduce, "time", SimpleNamespace(monotonic=iter([0.0, 21600.0]).__next__))
        monkeypatch.setattr(sys, "argv", ["reproduce", REPO, COMMIT, "--out", str(out), *options])
        reproduce.main()
        return out

    return invoke


@pytest.fixture
def public_hub(run_pair, tmp_path):
    hub = sys.modules["huggingface_hub"]
    hub.constants = SimpleNamespace(HF_HUB_OFFLINE=False)
    info = SimpleNamespace(id=REPO, sha=COMMIT, private=False, gated=False, default_sha=COMMIT)

    def metadata(repo, *, revision, timeout):
        assert repo == REPO and timeout > 0
        if revision is None:
            root = tmp_path / "source"
            files = [SimpleNamespace(rfilename=p.relative_to(root).as_posix()) for p in root.rglob("*") if p.is_file()]
            return SimpleNamespace(**(vars(info) | {"sha": info.default_sha, "siblings": files}))
        assert revision == COMMIT
        return info

    def api(*, endpoint, token):
        assert endpoint == "https://huggingface.co" and token is False
        return SimpleNamespace(model_info=metadata)

    hub.HfApi = api
    return info


@pytest.mark.parametrize("change", [None, "trainer_state.json", "extra/optimizer.pt", "missing"])
def test_staged_release_matches_public_inventory(run_pair, public_hub, tmp_path, change):
    upload = tmp_path / "source"
    original = upload.rename(tmp_path / "original")
    (original / "trainer_state.json").write_text("{}")
    pins = stage_adapter.stage(original, upload, ARTICLE)
    (upload / ".gitattributes").write_text("*.safetensors filter=lfs\n")
    if change == "missing":
        (upload / evaluate.ADAPTER_CONFIG).unlink()
    elif change:
        (upload / change).parent.mkdir(exist_ok=True)
        (upload / change).write_text("unexpected")
    if change:
        with pytest.raises(ValueError, match="Unexpected or missing files"):
            run_pair("--check-public", "--writeup", ARTICLE)
        assert not (tmp_path / "out/public.json").exists()
        assert not any((tmp_path / "out/hub").iterdir())
    else:
        root = run_pair("--check-public", "--writeup", ARTICLE)
        assert json.loads((root / "public.json").read_bytes())["sha256"] == pins


@pytest.mark.parametrize("change", ["missing", "changed", "renamed", "duplicate"])
def test_final_release_requires_the_staged_license(run_pair, public_hub, tmp_path, change):
    upload = tmp_path / "source"
    card = (Path(__file__).parent / "cards/model.md").read_bytes()
    (upload / "README.md").write_bytes(card.replace(b"WRITEUP_ADDRESS", ARTICLE.encode()))
    original = (Path(__file__).resolve().parents[2] / "APACHE-2.0.txt").read_bytes()
    if change == "changed":
        (upload / "LICENSE").write_bytes(b"!" + original[1:])
    if change in {"renamed", "duplicate"}:
        (upload / "LICENSE.md").write_bytes(original)
    if change == "duplicate":
        (upload / "LICENSE").write_bytes(original)
    with pytest.raises(ValueError, match="Unexpected or missing files|license"):
        run_pair("--check-public", "--writeup", ARTICLE)
    assert not (tmp_path / "out/public.json").exists()
    assert not (tmp_path / "out/checkpoint").exists()


def test_public_check_stops_before_inference(run_pair, public_hub):
    root = run_pair("--check-public")
    evidence = json.loads((root / "public.json").read_bytes())
    assert evidence == {
        "endpoint": "https://huggingface.co",
        "adapter": REPO,
        "adapter_revision": COMMIT,
        "sha256": check.check_adapter(root / "checkpoint"),
    }
    assert {p.name for p in root.iterdir()} == {"public.json", "hub", "checkpoint"}


@pytest.mark.parametrize("problem", [None, "draft", "link", "moved"])
def test_article_and_default_revision_check(run_pair, public_hub, tmp_path, problem):
    local = (Path(__file__).parent / "cards/model.md").read_bytes()
    card = local.replace(b"WRITEUP_ADDRESS", ARTICLE.encode())
    if problem == "draft":
        card = local
    elif problem == "link":
        card = card.replace(ARTICLE.encode(), b"https://example.org/stale")
    elif problem == "moved":
        public_hub.default_sha = "b" * 40
    (tmp_path / "source" / "README.md").write_bytes(card)
    license_bytes = (Path(__file__).resolve().parents[2] / "APACHE-2.0.txt").read_bytes()
    (tmp_path / "source" / "LICENSE").write_bytes(license_bytes)
    if problem:
        with pytest.raises(ValueError, match="model card|exact revision"):
            run_pair("--check-public", "--writeup", ARTICLE)
        assert not (tmp_path / "out/public.json").exists()
        return
    root = run_pair("--check-public", "--writeup", ARTICLE)
    evidence = json.loads((root / "public.json").read_bytes())
    assert evidence["model_card_sha256"] == hashlib.sha256(card).hexdigest()
    assert evidence["license_sha256"] == hashlib.sha256(license_bytes).hexdigest()
    assert evidence["default_revision"] == COMMIT
    assert (
        set(evidence["sha256"])
        == {p.name for p in (root / "checkpoint").iterdir()}
        == set(check.ADAPTER | check.PROCESSOR)
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "other/model"),
        ("sha", "b" * 40),
        ("private", True),
        ("gated", "auto"),
        ("gated", None),
        ("private", None),
    ],
)
def test_public_check_rejects_unconfirmed_origin(run_pair, public_hub, field, value, tmp_path):
    setattr(public_hub, field, value)
    with pytest.raises(ValueError, match="public, ungated"):
        run_pair("--check-public")
    assert not (tmp_path / "out" / "checkpoint").exists()
    assert not (tmp_path / "out" / "public.json").exists()


def test_public_check_rejects_offline_cache(run_pair, public_hub):
    sys.modules["huggingface_hub"].constants.HF_HUB_OFFLINE = True
    with pytest.raises(ValueError, match="offline"):
        run_pair("--check-public")


def test_public_check_rejects_changed_download(run_pair, public_hub, tmp_path):
    (tmp_path / "source" / evaluate.ADAPTER_WEIGHTS).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="adapter_model"):
        run_pair("--check-public")
    assert not (tmp_path / "out" / "public.json").exists()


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
        audit = check.audit(root, full=(REPO, COMMIT))
        assert [audit[arm]["correct"] for arm in ("release", "adapter")] == [177, 179]
        assert audit["paired"]["both_graded"] == 180
        assert audit["mean_credit"] == result["mean_credit"]
        assert all(audit[arm]["differences_from_archive"] == dict.fromkeys(check.FIELDS, 0) for arm in check.ARMS)
    with pytest.raises(FileExistsError):
        run_pair()


def test_full_audit_distinguishes_drift_from_inconsistent_evidence(run_pair):
    root = run_pair()
    with pytest.raises(ValueError, match="inputs.json"):
        check.audit(root, full=(REPO, "b" * 40))
    path = root / "adapter/replies.jsonl"
    rows = evaluate.load(path)
    rows[-1]["reasoning"] = "different wording"
    path.write_text(evaluate.dump(rows))
    audit = check.audit(root, full=(REPO, COMMIT))
    assert audit["adapter"]["differences_from_archive"]["reasoning"] == 1
    # Coordinated edits to both summary files must still disagree with the raw pairs.
    for name in ("compare.json", "finished.json"):
        path = root / name
        data = json.loads(path.read_bytes())
        data.get("paired", data)["difference"] = 0.0
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="compare.json"):
        check.audit(root, full=(REPO, COMMIT))


def test_full_audit_rejects_stale_summary_and_wrong_seed_order(run_pair):
    root = run_pair()
    path = root / "finished.json"
    data = json.loads(path.read_bytes())
    path.write_text(json.dumps(data | {"elapsed_seconds": 1.0}))
    with pytest.raises(ValueError, match="elapsed time"):
        check.audit(root, full=(REPO, COMMIT))
    data["mean_credit"]["adapter"] = 1.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="finished.json"):
        check.audit(root, full=(REPO, COMMIT))
    path = root / "release/replies.jsonl"
    rows = evaluate.load(path)
    rows[0], rows[60] = rows[60], rows[0]
    path.write_text(evaluate.dump(rows))
    with pytest.raises(ValueError, match="reply order"):
        check.audit(root, full=(REPO, COMMIT))


def test_wrong_processor_stops_before_inference(run_pair, tmp_path):
    (tmp_path / "source" / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="tokenizer.json"):
        run_pair()
    assert not (tmp_path / "out" / "release").exists()


@pytest.mark.parametrize(
    "args",
    [
        (REPO, "main"),
        ("../other", COMMIT),
        (REPO, COMMIT, "--out", str(Path(__file__).parent)),
        (REPO, COMMIT, "--writeup", ARTICLE),
        (REPO, COMMIT, "--smoke", "--writeup", ARTICLE),
    ],
)
def test_invalid_invocation_stops_before_download(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["reproduce", *args])
    with pytest.raises(SystemExit, match="2"):
        reproduce.main()
