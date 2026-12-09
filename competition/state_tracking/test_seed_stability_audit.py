"""Exercise the two-job archive contract with dummy outputs from the real reply writer."""

import json
import shutil

import pytest

from competition.role_conflict import replies

from . import seed_stability_audit as ss


def seal(folder):
    lines = [f"{ss.digest(folder / f)}  {f}\n" for f in ss.receipt_files(folder.name)]
    (folder / "finished.sha256").write_text("".join(lines))


@pytest.fixture
def raw(tmp_path):
    items = replies.load_items(ss.STUDY / "inputs.jsonl")

    def respond(item, seed):
        return {
            "response": "dummy",
            "reasoning": None,
            "error": None,
            "finish_reason": "stop",
            "prompt_tokens": 123,
            "completion_tokens": 12,
            "seconds": 1.5,
        }

    for mode, job in ss.JOBS.items():
        folder = tmp_path / mode
        folder.mkdir()
        for name, value in (("source.revision", ss.REVISION), ("mode", mode), ("slurm.id", job)):
            (folder / name).write_text(value + "\n")
        shutil.copyfile(ss.STUDY / f"{mode}.sha256", folder / "bundle.sha256")
        timing = ["train_start=1\ntrain_end=500\n"] if mode == "replication" else []
        for i, arm in enumerate(ss.ARMS[mode]):
            assert replies.collect_replies(respond, items, [0], folder / f"{arm}.jsonl", concurrency=1) == 0
            timing.append(f"{arm}_start={600 + i * 100}\n{arm}_end={700 + i * 100}\n")
        (folder / "timing.txt").write_text("".join(timing))
        if mode == "replication":
            (folder / "rows.sha256").write_text(ss.ROWS)
            checkpoint = {
                "adapter_config.json": ss.manifest(mode)["adapter/adapter_config.json"],
                "adapter_model.safetensors": "a" * 64,
                "trainer_state.json": "b" * 64,
                "epoch": 1.0,
                "global_step": 71,
                "max_steps": 71,
            }
            (folder / "checkpoint.json").write_text(json.dumps(checkpoint))
        seal(folder)
    return tmp_path


def change_first(folder, arm, **changes):
    path = folder / f"{arm}.jsonl"
    rows = path.read_text().splitlines()
    rows[0] = json.dumps(json.loads(rows[0]) | changes)
    path.write_text("\n".join(rows) + "\n")
    seal(folder)


def test_receipts(raw):
    assert ss.audit(raw)["prompt_tokens_per_arm"] == 36 * 123
    shutil.rmtree(raw / "reference")
    assert ss.audit(raw, "replication")["arms"] == ["seed2", "seed3"]
    with pytest.raises(FileNotFoundError):
        ss.audit(raw)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", False),
        ("attempts", 2),
        ("item_id", "other"),
        ("prompt_tokens", 122),
        ("error", "request failed"),
        ("finish_reason", "length"),
        ("completion_tokens", 769),
        ("seconds", -1),
        ("response", 42),
    ],
)
def test_invalid_replies(raw, field, value):
    change_first(raw / "reference", "release", **{field: value})
    with pytest.raises(ValueError):
        ss.audit(raw)


def test_valid_failures_are_observations(raw):
    change_first(raw / "reference", "release", finish_reason="length", completion_tokens=768)
    change_first(raw / "replication", "seed3", malformed="missing end", response=None)
    assert ss.audit(raw)["requests_per_arm"] == 36


def test_prompt_lengths_across_workers(raw):
    for arm in ss.ARMS["reference"]:
        change_first(raw / "reference", arm, prompt_tokens=124)
    with pytest.raises(ValueError, match="across jobs"):
        ss.audit(raw)


@pytest.mark.parametrize("name", ["source.revision", "mode", "slurm.id", "timing.txt", "rows.sha256", "bundle.sha256"])
def test_resealed_wrong_receipts(raw, name):
    folder = raw / "replication"
    (folder / name).write_text("unexpected\n")
    seal(folder)
    with pytest.raises(ValueError):
        ss.audit(raw)


@pytest.mark.parametrize(
    "key,value",
    [
        ("global_step", 70),
        ("epoch", True),
        ("max_steps", 72),
        ("adapter_config.json", "a" * 64),
        ("adapter_model.safetensors", ss.manifest("reference")["adapter/adapter_model.safetensors"]),
        ("adapter_model.safetensors", ss.manifest("replication")["adapter/adapter_model.safetensors"]),
        ("trainer_state.json", "missing"),
    ],
)
def test_resealed_checkpoint(raw, key, value):
    folder = raw / "replication"
    path = folder / "checkpoint.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {key: value}))
    seal(folder)
    with pytest.raises(ValueError):
        ss.audit(raw)


def test_changed_bytes_and_links(raw):
    folder = raw / "reference"
    path = folder / "release.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksums"):
        ss.audit(raw)
    path.unlink()
    path.symlink_to(folder / "seed0.jsonl")
    with pytest.raises(ValueError, match="Linked"):
        ss.audit(raw)
