"""Exercise the blind collector with fake model outputs and no network or answer keys."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from . import gym_transfer_audit as archive
from . import gym_transfer_worker as worker
from .gym_transfer_preflight import RESULTS, SUFFIX, assignment, inspect, registered


def inputs():
    return [
        {
            "item_id": f"fake-{i}",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"Question {i}\n\nReply with only the final answer."},
            ],
        }
        for i in range(120)
    ]


def encode(rows):
    return b"".join((json.dumps(row) + "\n").encode() for row in rows)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_blind_prompt_boundary():
    rows = inputs()
    data = encode(rows)
    assert len(worker.validate(data, sha(data))) == 120
    for expected in (None, "a" * 64):
        with pytest.raises(ValueError, match="registration"):
            worker.validate(data, expected)
    for changed in (
        rows[:-1],
        [rows[0] | {"expected": "42"}, *rows[1:]],
        [rows[0] | {"item_id": rows[1]["item_id"]}, *rows[1:]],
        [rows[0] | {"messages": rows[1]["messages"]}, *rows[1:]],
        [rows[0] | {"messages": [*rows[0]["messages"], {"role": "assistant", "content": "42"}]}, *rows[1:]],
    ):
        bad = encode(changed)
        with pytest.raises(ValueError):
            worker.validate(bad, sha(bad))
    duplicate = data.replace(b'{"item_id":', b'{"item_id":"x","item_id":', 1)
    with pytest.raises(ValueError, match="Duplicate"):
        worker.validate(duplicate, sha(duplicate))


def dummy(uid):
    return {
        "item_id": uid,
        "seed": 0,
        "finish_reason": "length",
        "seconds": 1,
        "prompt_tokens": 23,
        "completion_tokens": 1536,
        "error": None,
        "response": None,
        "reasoning": None,
    }


def test_invalid_replies(tmp_path):
    path = tmp_path / "replies.jsonl"
    for bad in ({"seed": False}, {"error": "timeout"}, {"completion_tokens": 1535}, {"attempts": 2}, {"seconds": 0}):
        path.write_bytes(encode([dummy("a") | bad]))
        with pytest.raises(ValueError):
            worker.check_replies(path, ["a"])
    for field in ("response", "reasoning"):
        reply = dummy("a")
        del reply[field]
        for row in (reply, reply | {field: 42}):
            path.write_bytes(encode([row]))
            with pytest.raises(ValueError, match=field):
                worker.check_replies(path, ["a"])
    with pytest.raises(ValueError, match="Incomplete"):
        worker.check_replies(path, ["b"])


@pytest.mark.parametrize("incomplete", [True, False])
def test_two_arms_and_serial_replay_guard(tmp_path, monkeypatch, incomplete):
    rows = inputs()
    data = encode(rows)
    monkeypatch.setattr(worker, "REQUEST_SHA", sha(data))
    monkeypatch.setattr(worker, "PROJECT", tmp_path)
    commit = Mock()
    monkeypatch.setattr(worker, "verify_host", Mock())
    monkeypatch.setattr(worker, "ADAPTERS", {"grpo": ("checkpoint", sha(b"weights"))})
    monkeypatch.setattr(worker, "CONFIG_HASH", sha(b"config"))
    directory = tmp_path / "checkpoints/checkpoint"
    directory.mkdir(parents=True)
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    (directory / "adapter_config.json").write_bytes(b"config")
    called = []

    def collect(args, path, started, commit):
        called.append(path.parent.name)
        assert ("--adapter" in args) == (path.parent.name == "grpo")
        assert Path(args[args.index("--items") + 1]).read_bytes() == data
        for option, value in (("--max-tokens", "1536"), ("--retries", "1"), ("--seeds", "0"), ("--concurrency", "1")):
            assert args[args.index(option) + 1] == value
        batch = rows[:-1] if incomplete and len(called) == 2 else rows
        path.write_bytes(encode([dummy(row["item_id"]) | {"seconds": len(called)} for row in batch]))

    monkeypatch.setattr(worker, "run_arm", collect)
    if incomplete:
        with pytest.raises(ValueError, match="Incomplete"):
            worker.measure("c" * 40, data, worker.time.monotonic(), commit=commit)
    else:
        worker.measure("c" * 40, data, worker.time.monotonic(), commit=commit)
    out = tmp_path / "evals" / worker.LABEL
    assert (out / "finished.json").exists() == (not incomplete)
    assert (out / "grpo/replies.jsonl").exists()
    assert commit.call_count >= 3
    with pytest.raises(FileExistsError):
        worker.measure("c" * 40, data, worker.time.monotonic(), commit=commit)
    assert called == ["release", "grpo"]
    if incomplete:
        with pytest.raises(FileNotFoundError):
            archive.audit(out, "c" * 40)
        return

    def rehash():
        digests = {name: sha((out / name).read_bytes()) for name in archive.FILES}
        (out / "sha256.json").write_text(json.dumps(digests))

    rehash()
    assert archive.audit(out, "c" * 40)["pairs"] == 120
    with pytest.raises(ValueError, match="launch settings"):
        archive.audit(out, "d" * 40)
    release, grpo = (out / arm / "replies.jsonl" for arm in called)
    left, right = release.read_bytes(), grpo.read_bytes()
    release.write_bytes(right)
    grpo.write_bytes(left)
    with pytest.raises(ValueError, match="archive digest"):
        archive.audit(out, "c" * 40)
    # Local checksums alone would accept the swapped downloads.
    rehash()
    with pytest.raises(ValueError, match="worker reply hashes"):
        archive.audit(out, "c" * 40)


def test_offline_overlap_and_projection():
    rows = inputs()
    data = encode(rows)
    result = inspect(data, sha(data))
    assert [v["distinct_questions"] for v in result["references"].values()] == [174, 90, 300]
    rows[0]["messages"][1]["content"] = "Question   1" + SUFFIX
    data = encode(rows)
    with pytest.raises(ValueError, match="normalizing"):
        inspect(data, sha(data))
    for name in ("gym-probe-1", "gym-probe-2", "pool-st-1"):
        path = RESULTS / name / ("train_items.jsonl" if name == "pool-st-1" else "items.jsonl")
        # The ID is still synthetic. Overlap must be detected by prompt content.
        prompt = json.loads(path.read_text().splitlines()[0])["messages"][1]["content"]
        rows[0]["messages"][1]["content"] = "  " + prompt.removesuffix(SUFFIX) + SUFFIX
        data = encode(rows)
        with pytest.raises(ValueError, match=name):
            inspect(data, sha(data))
    with pytest.raises(ValueError, match="mismatched"):
        inspect(data, "0" * 64)


def test_pinned_roster_has_balanced_settings_and_no_prompt_overlap():
    data = (RESULTS / worker.LABEL / "inputs.jsonl").read_bytes()
    report = registered(data)
    assert report["first_prefix_with_all_tasks"] == 31
    assert len(report["by_task"]) == 12 and set(report["by_task"].values()) == {10}
    assert report["blind_sha256"] in (RESULTS / worker.LABEL / "design.md").read_text()
    ids = worker.validate(data, worker.REQUEST_SHA)
    with pytest.raises(ValueError, match="order"):
        assignment(ids[::-1])
    with pytest.raises(ValueError, match="ten distinct"):
        assignment(ids[:-1])
    with pytest.raises(ValueError, match="mismatched"):
        registered(data + b"\n")


def test_timeout_reserve_applies_before_starting_an_arm(tmp_path, monkeypatch):
    process = Mock()
    monkeypatch.setattr(worker.subprocess, "Popen", process)
    with pytest.raises(TimeoutError, match="No collection time"):
        worker.run_arm(["fixture"], tmp_path / "replies.jsonl", worker.time.monotonic() - worker.TIMEOUT + 119)
    process.assert_not_called()


def test_platform_independent_launch_record():
    # SHA-256 of the original registered Modal settings at bd590d69 for this placeholder revision.
    record = json.dumps(worker.job_record("c" * 40), sort_keys=True).encode()
    assert sha(record) == "b084eb81a5cfeb3c1c56bd6afc6d16cf2d364a2c4c62f130e567bb4e4367a29d"


def test_mounted_input_cli(monkeypatch):
    revision = "f" * 40
    read = Mock(return_value=b"fixture")
    measure = Mock()
    monkeypatch.setattr(worker.sys, "argv", ["worker", "--revision", revision])
    monkeypatch.setattr(worker, "measure", measure)
    monkeypatch.setattr(worker.time, "monotonic", lambda: 123)
    monkeypatch.setattr(Path, "read_bytes", lambda path: read(str(path)))
    worker.main()
    read.assert_called_once_with("/workspace/competition/state_tracking/results/gym-transfer-1/inputs.jsonl")
    measure.assert_called_once_with(revision, b"fixture", 123)
