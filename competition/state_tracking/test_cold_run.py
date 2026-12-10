"""The cold rerun's command, clone check, environment and reading of the wrapper's first line."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from . import cold_run, reproduce
from . import rehearsal_audit as check
from .test_reproduce import COMMIT, REPO, run_pair  # noqa: F401


def test_command_is_the_manifest_command():
    words = cold_run.command("owner/adapter", COMMIT, smoke=False)
    assert " ".join(words) == f"python -m competition.state_tracking.reproduce owner/adapter {COMMIT}"
    assert cold_run.command("owner/adapter", COMMIT, smoke=True) == [*words, "--smoke"]


@pytest.mark.parametrize("mode", ["full", "smoke"])
@pytest.mark.parametrize("named", [True, False])
def test_output_root_is_read_from_the_wrapper(mode, named, tmp_path, monkeypatch, capsys):
    """The wrapper announces its directory before it downloads anything, and the launcher reads that line."""

    class Stopped(Exception):
        pass

    def stop(*args, **kwargs):
        raise Stopped

    monkeypatch.setattr(reproduce, "stage", stop)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    words = cold_run.command("owner/adapter", COMMIT, smoke=mode == "smoke")[2:]
    if named:
        words += ["--out", str(tmp_path / "new")]
    monkeypatch.setattr(sys, "argv", words)
    with pytest.raises(Stopped):
        reproduce.main()
    first = capsys.readouterr().out.splitlines()[0]
    root = cold_run.find_output_root(first + "\n")
    assert root is not None and root.is_dir() and root.parent == tmp_path.resolve()
    assert (root.name == "new") is named
    assert cold_run.find_output_root(f"check-public output in {root}\n") is None
    assert cold_run.find_output_root(f"saw {first}\n") is None


def test_environment_points_caches_at_the_scratch_and_drops_the_launcher_path():
    inherited = {"PYTHONPATH": "/workspace", "HF_HOME": "/mnt/halo/hf", "TZ": "UTC"}
    assert cold_run.build_environment(inherited, Path("/scratch")) == {
        "TZ": "UTC",
        "HF_HOME": "/scratch/hf",
        "HF_DATASETS_CACHE": "/scratch/hf/datasets",
        "TMPDIR": "/scratch/tmp",
        "HALO_DATA_ROOT": "/scratch",
    }
    assert inherited["HF_HOME"] == "/mnt/halo/hf"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_only_a_fresh_clone_passes(tmp_path):
    def git(*words):
        return subprocess.check_output(["git", "-C", str(tmp_path), *words], text=True).strip()

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("*.log\n")
    (tmp_path / "tracked.txt").write_text("one\n")
    git("add", "-A")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "first")
    assert cold_run.require_clean_checkout(tmp_path) == git("rev-parse", "HEAD")
    for name, text in (("run.log", "ignored\n"), ("new.txt", "untracked\n"), ("tracked.txt", "two\n")):
        path = tmp_path / name
        before = path.read_text() if path.exists() else None
        path.write_text(text)
        with pytest.raises(ValueError, match="not a fresh clone"):
            cold_run.require_clean_checkout(tmp_path)
        path.write_text(before) if before is not None else path.unlink()
    assert cold_run.require_clean_checkout(tmp_path) == git("rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("label", "mode"),
    [
        ("cold-run-1", "run"),
        ("cold-smoke-12", "smoke"),
        ("cold-preflight-3", "preflight"),
        ("cold-run-0", None),
        ("cold-run-1x", None),
    ],
)
def test_labels(label, mode):
    found = cold_run.LABEL.fullmatch(label)
    assert (found[1] if found else None) == mode


def test_saved_output_passes_the_full_audit(run_pair, tmp_path):  # noqa: F811
    """What the launcher keeps of a full run is all the audit reads, the six downloaded adapter files included."""
    root = run_pair()
    kept = tmp_path / "kept"
    kept.mkdir()
    saved = cold_run.save_output(root, kept)
    assert saved == kept / "output"
    names = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(saved).as_posix() for p in saved.rglob("*") if p.is_file())
    assert {f"checkpoint/{name}" for name in check.ADAPTER | check.PROCESSOR} <= set(names)
    audit = check.audit(saved, full=(REPO, COMMIT))
    assert audit["paired"]["both_graded"] == 180
    assert all(audit[arm]["differences_from_archive"] == dict.fromkeys(check.FIELDS, 0) for arm in check.ARMS)
    (saved / "checkpoint" / "adapter_config.json").unlink()
    with pytest.raises(ValueError, match="rehearsal file"):
        check.audit(saved, full=(REPO, COMMIT))
