"""Exercise the blind collector with fake model outputs and no network or answer keys."""

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("modal")
from . import gym_transfer_modal as worker  # noqa: E402
from .gym_transfer_preflight import RESULTS, SUFFIX, inspect  # noqa: E402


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
    }


def test_invalid_replies(tmp_path):
    path = tmp_path / "replies.jsonl"
    for bad in ({"seed": False}, {"error": "timeout"}, {"completion_tokens": 1535}, {"attempts": 2}, {"seconds": 0}):
        path.write_bytes(encode([dummy("a") | bad]))
        with pytest.raises(ValueError):
            worker.check_replies(path, ["a"])
    with pytest.raises(ValueError, match="Incomplete"):
        worker.check_replies(path, ["b"])


@pytest.mark.parametrize("incomplete", [True, False])
def test_two_arms_and_serial_replay_guard(tmp_path, monkeypatch, incomplete):
    rows = inputs()
    data = encode(rows)
    monkeypatch.setattr(worker, "REQUEST_SHA", sha(data))
    monkeypatch.setattr(worker, "PROJECT", tmp_path)
    monkeypatch.setattr(worker, "volume", Mock())
    monkeypatch.setattr(worker, "verify_host", Mock())
    monkeypatch.setattr(worker, "ADAPTERS", {"grpo": ("checkpoint", sha(b"weights"))})
    monkeypatch.setattr(worker, "CONFIG_HASH", sha(b"config"))
    directory = tmp_path / "checkpoints/checkpoint"
    directory.mkdir(parents=True)
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    (directory / "adapter_config.json").write_bytes(b"config")
    called = []

    def collect(args, path, started):
        called.append(path.parent.name)
        assert ("--adapter" in args) == (path.parent.name == "grpo")
        assert Path(args[args.index("--items") + 1]).read_bytes() == data
        for option, value in (("--max-tokens", "1536"), ("--retries", "1"), ("--seeds", "0"), ("--concurrency", "1")):
            assert args[args.index(option) + 1] == value
        batch = rows[:-1] if incomplete and len(called) == 2 else rows
        path.write_bytes(encode([dummy(row["item_id"]) for row in batch]))

    monkeypatch.setattr(worker, "run_arm", collect)
    if incomplete:
        with pytest.raises(ValueError, match="Incomplete"):
            worker.measure("c" * 40, data)
    else:
        worker.measure("c" * 40, data)
    out = tmp_path / "evals" / worker.LABEL
    assert (out / "finished.json").exists() == (not incomplete)
    assert (out / "grpo/replies.jsonl").exists()
    assert worker.volume.commit.call_count >= 3
    with pytest.raises(FileExistsError):
        worker.measure("c" * 40, data)
    assert called == ["release", "grpo"]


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
