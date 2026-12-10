"""Run the cold run's launcher without Modal or a GPU: the claim, the loop around the command and the preflight,
with the volume, Modal's identifiers and the command replaced."""

import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

REVISION = "c" * 40
ADAPTER = ("owner/adapter", "a" * 40)
NAME = "competition.state_tracking.reproduce_modal"
# Stands in for the wrapper: announces its folder, writes what a run writes, waits, then ends with a status.
WRAPPER = """
import pathlib, sys, time
root, status = pathlib.Path(sys.argv[1]), int(sys.argv[2])
print(f"full output in {root}", flush=True)
for arm in ("release", "adapter"):
    (root / arm).mkdir(parents=True)
    (root / arm / "replies.jsonl").write_text(arm)
(root / "checkpoint").mkdir()
(root / "checkpoint" / "adapter_config.json").write_text("{}")
time.sleep(0.5)
if status == 0:
    (root / "finished.json").write_text("{}")
sys.exit(status)
"""


@pytest.fixture(scope="module")
def launcher(tmp_path_factory):
    """The launcher imported against a one-commit clone that holds this version of it, as a launch requires."""
    clone = tmp_path_factory.mktemp("clone")
    copy = clone / "competition/state_tracking/reproduce_modal.py"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("reproduce_modal.py"), copy)
    git = ["git", "-C", str(clone), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for words in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "first"]):
        subprocess.check_call([*git, *words])
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HALO_COLD_CHECKOUT", str(clone))
        patch.delitem(sys.modules, NAME, raising=False)
        yield importlib.import_module(NAME)


@pytest.fixture
def stage(launcher, tmp_path, monkeypatch):
    commits = []
    monkeypatch.setattr(launcher, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(launcher, "SCRATCH", tmp_path / "scratch")
    monkeypatch.setattr(launcher, "WORKSPACE", str(Path.cwd()))
    monkeypatch.setattr(launcher, "SAVE_EVERY_S", 0.05)
    monkeypatch.setattr(launcher, "volume", SimpleNamespace(commit=lambda: commits.append(1)))
    monkeypatch.setattr(launcher.modal, "current_function_call_id", lambda: "fc-test")
    monkeypatch.setattr(launcher.modal, "current_input_id", lambda: "in-test")
    monkeypatch.setenv("HALO_COLD_REVISION", REVISION)
    return SimpleNamespace(launcher=launcher, results=tmp_path / "results", root=tmp_path / "wrote", commits=commits)


def wrapper(stage, monkeypatch, status: int, gpu: str = "NVIDIA H200, 143771 MiB"):
    words = [sys.executable, "-c", WRAPPER, str(stage.root), str(status)]
    monkeypatch.setattr(stage.launcher, "command", lambda *args, **kwargs: words)
    monkeypatch.setattr(stage.launcher.subprocess, "check_output", lambda *args, **kwargs: gpu + "\n")


def record(stage, label: str) -> dict:
    return json.loads((stage.results / label / "job.json").read_text())


def test_a_run_keeps_its_output_and_starts_once(stage, monkeypatch):
    wrapper(stage, monkeypatch, 0)
    stage.launcher.execute(REVISION, *ADAPTER, "cold-run-1", smoke=False)
    job = record(stage, "cold-run-1")
    assert job["passed"] is True and job["returncode"] == 0 and job["elapsed_seconds"] >= 0.5
    assert job["revision"] == REVISION and job["gpu"] == "NVIDIA H200, 143771 MiB"
    assert job["provider"]["function_call_id"] == "fc-test" and job["provider"]["input_id"] == "in-test"
    out = stage.results / "cold-run-1"
    kept = sorted(p.relative_to(out / "output").as_posix() for p in (out / "output").rglob("*") if p.is_file())
    assert kept == [
        "adapter/replies.jsonl",
        "checkpoint/adapter_config.json",
        "finished.json",
        "release/replies.jsonl",
    ]
    assert [(out / f"partial-{arm}.jsonl").read_text() for arm in ("release", "adapter")] == ["release", "adapter"]
    assert len(stage.commits) >= 3
    before = (out / "job.json").read_bytes()
    with pytest.raises(FileExistsError):
        stage.launcher.execute(REVISION, *ADAPTER, "cold-run-1", smoke=False)
    assert (out / "job.json").read_bytes() == before


def test_a_failed_command_is_recorded_as_not_passed(stage, monkeypatch):
    wrapper(stage, monkeypatch, 3)
    with pytest.raises(RuntimeError, match="status 3"):
        stage.launcher.execute(REVISION, *ADAPTER, "cold-smoke-1", smoke=True)
    job = record(stage, "cold-smoke-1")
    assert job["passed"] is False and job["returncode"] == 3
    assert (stage.results / "cold-smoke-1" / "output" / "release" / "replies.jsonl").is_file()
    assert not (stage.results / "cold-smoke-1" / "output" / "finished.json").exists()


def test_a_refused_start_claims_nothing(stage, monkeypatch):
    wrapper(stage, monkeypatch, 0)
    with pytest.raises(ValueError, match="clone of"):
        stage.launcher.execute("d" * 40, *ADAPTER, "cold-run-1", smoke=False)
    with pytest.raises(ValueError, match="cold-run-1"):
        stage.launcher.execute(REVISION, *ADAPTER, "cold-smoke-1", smoke=False)
    assert not stage.results.exists() and not stage.root.exists()


def test_another_gpu_stops_before_the_command(stage, monkeypatch):
    wrapper(stage, monkeypatch, 0, gpu="NVIDIA H100, 81559 MiB")
    with pytest.raises(RuntimeError, match="H200"):
        stage.launcher.execute(REVISION, *ADAPTER, "cold-run-2", smoke=False)
    assert record(stage, "cold-run-2")["passed"] is False and not stage.root.exists()


@pytest.mark.parametrize("stray", [None, "halo", "config"])
def test_preflight_passes_only_inside_the_clone_and_the_scratch(stage, monkeypatch, stray):
    launcher = stage.launcher
    found = {
        "halo": f"{launcher.WORKSPACE}/halo/__init__.py",
        "competition.state_tracking": f"{launcher.WORKSPACE}/competition/state_tracking/__init__.py",
        "config": f"{launcher.SCRATCH}/hf/hub/models/config.json",
    }
    if stray:
        found[stray] = f"/usr/lib/python3/site-packages/{stray}"
    seen = []

    def probe(words, **kwargs):
        seen.append((words[3:], kwargs["cwd"], "PYTHONPATH" in kwargs["env"], kwargs["env"]["HF_HOME"]))
        return json.dumps(found) + "\n"

    monkeypatch.setattr(launcher.subprocess, "check_output", probe)
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    if stray:
        with pytest.raises(RuntimeError, match=stray):
            launcher.preflight.local(REVISION, "cold-preflight-1")
    else:
        launcher.preflight.local(REVISION, "cold-preflight-1")
    job = record(stage, "cold-preflight-1")
    assert job["passed"] is (stray is None) and job["outside"] == ([stray] if stray else [])
    assert job["command"] == "python -m competition.state_tracking.reproduce --help"
    assert seen == [(list(launcher.release_of_recipe()), launcher.WORKSPACE, False, f"{launcher.SCRATCH}/hf")]
