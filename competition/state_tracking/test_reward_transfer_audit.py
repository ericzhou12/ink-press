"""Exercise the terminal handoff with synthetic replies to the answer-free projection of the frozen prompts."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from . import reward_transfer_audit as archive
from . import reward_transfer_worker as worker

RESULTS = Path(__file__).parent / "results"
LAUNCH = RESULTS / "reward-transfer-1"


def manifest(root):
    (root / "finished.sha256").write_text("".join(f"{worker.sha256(root / f)}  {f}\n" for f in archive.FILES))


def reseal(root):
    worker.seal(root, "finished", json.loads((root / "job.json").read_text()), time.monotonic() - 30)


@pytest.fixture
def raw(tmp_path):
    data = (RESULTS / "gym-transfer-1/inputs.jsonl").read_bytes()
    (tmp_path / "inputs.jsonl").write_bytes(data)
    worker.save_record(tmp_path, "job", archive.expected_job())
    for arm in archive.ARMS:
        (tmp_path / arm).mkdir()
        with (tmp_path / arm / "replies.jsonl").open("w") as file:
            for i, line in enumerate(data.splitlines()):
                row = {
                    "item_id": json.loads(line)["item_id"],
                    "seed": 0,
                    "error": None,
                    "prompt_tokens": 30 + i,
                    "completion_tokens": 1536 if i == 0 else 5,
                    "finish_reason": "length" if i == 0 else "stop",
                    "seconds": 1.2,
                    "attempts": None,
                    "response": None if i == 0 else f"synthetic-{arm}",
                    "reasoning": None,
                    "first_kind": "text",
                    "first_token": "dummy",
                    "malformed": None,
                }
                file.write(json.dumps(row) + "\n")
    reseal(tmp_path)
    return tmp_path


def test_registered_bundle_and_cli(raw):
    job = archive.expected_job()
    assert job["revision"] == (LAUNCH / "source.revision").read_text().strip()
    bundle = (LAUNCH / "mit-bundle.sha256").read_text().splitlines()
    for arm, pins in job["checkpoint_sha256"].items():
        assert len(pins) == 6
        for name, digest in pins.items():
            assert f"{digest}  adapters/{arm}/{name}" in bundle
    report = archive.audit(raw)
    assert report["pairs"] == 120
    assert report["revision"] == job["revision"]
    assert report["replies_sha256"] == {arm: worker.sha256(raw / arm / "replies.jsonl") for arm in archive.ARMS}
    output = subprocess.check_output(
        [sys.executable, "-BS", "-m", "competition.state_tracking.reward_transfer_audit", str(raw)],
        cwd=RESULTS.parents[2],
        text=True,
    )
    assert json.loads(output) == report
    assert "synthetic" not in output


@pytest.mark.parametrize("change", ["duplicate", "extra", "missing", "wrong", "swapped", "failed", "linked"])
def test_terminal_evidence(raw, change):
    path = raw / "finished.sha256"
    lines = path.read_text().splitlines()
    if change == "duplicate":
        path.write_text("\n".join([*lines, lines[0]]) + "\n")
    elif change == "extra":
        path.write_text(path.read_text() + "0" * 64 + "  ../unregistered.txt\n")
    elif change == "missing":
        path.unlink()
    elif change == "wrong":
        (raw / "finished.json").write_text("{}")
    elif change == "swapped":
        left, right = (raw / arm / "replies.jsonl" for arm in archive.ARMS)
        a, b = left.read_bytes(), right.read_bytes()
        left.write_bytes(b)
        right.write_bytes(a)
        manifest(raw)
    elif change == "failed":
        (raw / "failed.json").write_text("{}")
    else:
        original = path.rename(raw / "another.sha256")
        path.symlink_to(original)
    with pytest.raises(ValueError):
        archive.audit(raw)


@pytest.mark.parametrize(
    "change", ["revision", "adapter", "processor", "flags", "order", "input", "elapsed", "duplicate"]
)
def test_rehashed_launch_drift(raw, change):
    job = json.loads((raw / "job.json").read_text())
    if change == "revision":
        job["revision"] = "a" * 40
    elif change == "adapter":
        job["checkpoint_sha256"]["ordinary"] = job["checkpoint_sha256"]["permuted"]
    elif change == "processor":
        del job["checkpoint_sha256"]["permuted"]["processor_config.json"]
    elif change == "flags":
        cmd = job["commands"]["ordinary"]
        cmd[cmd.index("--max-tokens") + 1] = "768"
    elif change == "order":
        job["commands"] = dict(reversed(job["commands"].items()))
    elif change == "input":
        path = raw / "inputs.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
    worker.save_record(raw, "job", job)
    reseal(raw)
    if change == "elapsed":
        finished = json.loads((raw / "finished.json").read_text())
        worker.save_record(raw, "finished", finished | {"elapsed_seconds": 29_001})
        manifest(raw)
    elif change == "duplicate":
        path = raw / "job.json"
        path.write_text('{"hardware":"H200",' + path.read_text()[1:])
        manifest(raw)
    with pytest.raises(ValueError):
        archive.audit(raw)


@pytest.mark.parametrize("change", ["incomplete", "order", "prompt", "error", "retry", "seed", "cutoff", "clone"])
def test_resealed_invalid_replies(raw, change):
    path = raw / "permuted/replies.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "incomplete":
        rows.pop()
    elif change == "order":
        rows.reverse()
    elif change == "clone":
        rows = [json.loads(line) for line in (raw / "ordinary/replies.jsonl").read_text().splitlines()]
    else:
        rows[0].update(
            {
                "prompt": {"prompt_tokens": 1},
                "error": {"error": "failed"},
                "retry": {"attempts": 2},
                "seed": {"seed": 1},
                "cutoff": {"completion_tokens": 100},
            }[change]
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    reseal(raw)
    with pytest.raises(ValueError):
        archive.audit(raw)
