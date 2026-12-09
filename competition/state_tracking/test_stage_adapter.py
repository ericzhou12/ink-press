"""The staged adapter folder: only the pinned files, card and license, and no copy of a file that is not the adapter's."""

import hashlib
from pathlib import Path

import pytest

from . import rehearsal_audit, stage_adapter
from .release_card import PLACEHOLDER


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    """A checkpoint directory of stand-in files, with the pins set to their checksums, and extras beside them."""
    folder = tmp_path / "checkpoint-71"
    folder.mkdir()
    adapter, processor = {}, {}
    for pins, names in ((adapter, rehearsal_audit.ADAPTER), (processor, rehearsal_audit.PROCESSOR)):
        for name in names:
            (folder / name).write_bytes(f"content of {name}".encode())
            pins[name] = hashlib.sha256(f"content of {name}".encode()).hexdigest()
    monkeypatch.setattr(rehearsal_audit, "ADAPTER", adapter)
    monkeypatch.setattr(rehearsal_audit, "PROCESSOR", processor)
    (folder / "optimizer.pt").write_bytes(b"not for the Hub")
    (folder / "trainer_state.json").write_text("{}")
    return folder


def test_stage_pinned_files_with_card_and_repository_license(checkpoint, tmp_path):
    (checkpoint / "LICENSE").write_text("unrelated checkpoint license")
    out = tmp_path / "upload"
    files = stage_adapter.stage(checkpoint, out, None)
    pinned = set(rehearsal_audit.ADAPTER) | set(rehearsal_audit.PROCESSOR)
    assert set(files) == pinned and {path.name for path in out.iterdir()} == pinned | {"README.md", "LICENSE"}
    assert (out / "LICENSE").read_bytes() == (Path(__file__).resolve().parents[2] / "APACHE-2.0.txt").read_bytes()
    assert all((out / name).read_bytes() == (checkpoint / name).read_bytes() for name in pinned)
    assert PLACEHOLDER in (out / "README.md").read_text()
    with pytest.raises(FileExistsError):
        stage_adapter.stage(checkpoint, out, None)
    filled = tmp_path / "release"
    stage_adapter.stage(checkpoint, filled, "https://huggingface.co/spaces/someone/page")
    card = (filled / "README.md").read_text()
    assert PLACEHOLDER not in card and "Writeup: https://huggingface.co/spaces/someone/page" in card


def test_a_checkpoint_that_is_not_the_submitted_adapter_is_refused(checkpoint, tmp_path):
    name = next(iter(rehearsal_audit.ADAPTER))
    (checkpoint / name).write_bytes(b"another run's weights")
    with pytest.raises(ValueError, match="not the submitted adapter's file"):
        stage_adapter.stage(checkpoint, tmp_path / "upload", None)
    assert not (tmp_path / "upload").exists(), "nothing is written when a file fails its check"
    (checkpoint / name).unlink()
    with pytest.raises(ValueError, match="is missing"):
        stage_adapter.stage(checkpoint, tmp_path / "upload", None)
