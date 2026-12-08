"""Pass synthetic output through the real reply writer, worker receipt and offline DETAIL-1 check."""

import json
from pathlib import Path

import pytest

from competition.role_conflict import replies

from . import detail_audit as archive
from . import detail_worker as worker


@pytest.fixture
def raw(tmp_path, monkeypatch):
    folder = tmp_path / "raw"

    def run(args, *, timeout, check):
        path = Path(args[args.index("--out") + 1])
        items = replies.load_items(args[args.index("--items") + 1])

        def respond(item, seed):
            return {
                "response": f"synthetic {path.parent.name}",
                "reasoning": None,
                "finish_reason": "stop",
                "error": None,
                "seconds": 1,
                "prompt_tokens": 25,
                "completion_tokens": 4,
            }

        assert replies.collect_replies(respond, items, [0], path, 1) == 0

    monkeypatch.setattr(archive, "OUT", folder)
    monkeypatch.setattr(worker.gym, "verify_host", lambda: None)
    monkeypatch.setattr(
        worker,
        "checkpoint_hashes",
        lambda args: {
            "adapter_config.json": worker.gym.CONFIG_HASH,
            "adapter_model.safetensors": worker.gym.ADAPTERS["grpo"][1],
        },
    )
    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.collect((archive.HERE / "source.revision").read_text().strip(), folder)
    return folder


def test_complete_handoff_contains_no_reply_text(raw):
    result = archive.audit(raw)
    assert result["pairs"] == 44 and len(result["sha256"]) == 5
    assert "synthetic" not in json.dumps(result)


@pytest.mark.parametrize("problem", ["revision", "weights", "effort", "order", "length", "copied", "time"])
def test_rehashed_wrong_run_fails(raw, problem):
    job = json.loads((raw / "job.json").read_text())
    if problem == "revision":
        job["revision"] = "a" * 40
    elif problem == "weights":
        job["checkpoint_sha256"]["adapter_model.safetensors"] = "a" * 64
    elif problem == "effort":
        job["commands"]["release"].extend(["--extra-body", '{"reasoning_effort":"minimal"}'])
    elif problem == "order":
        job["commands"] = dict(reversed(job["commands"].items()))
    elif problem == "length":
        path = raw / "grpo/replies.jsonl"
        lines = path.read_text().splitlines()
        lines[0] = json.dumps(json.loads(lines[0]) | {"prompt_tokens": 26})
        path.write_text("\n".join(lines) + "\n")
    elif problem == "copied":
        (raw / "grpo/replies.jsonl").write_bytes((raw / "release/replies.jsonl").read_bytes())
    else:
        (raw / "finished.json").write_text('{"elapsed_seconds":15601,"last_stage":"grpo"}')
    (raw / "job.json").write_text(json.dumps(job))
    (raw / "finished.sha256").write_text("".join(f"{archive.digest(raw / f)}  {f}\n" for f in archive.FILES))
    with pytest.raises(ValueError):
        archive.audit(raw)


@pytest.mark.parametrize("problem", ["linked", "extra", "partial", "changed"])
def test_invalid_download_fails(raw, problem):
    if problem == "linked":
        path = raw / "grpo"
        path.symlink_to(path.rename(raw.parent / "elsewhere"))
    elif problem == "extra":
        (raw / "grpo/extra.txt").touch()
    elif problem == "partial":
        (raw / "incomplete.json").touch()
    else:
        (raw / "release/replies.jsonl").write_bytes(b"")
    with pytest.raises(ValueError):
        archive.audit(raw)
