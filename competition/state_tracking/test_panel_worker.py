"""Offline checks of the blind paired collectors and their run receipts."""

import hashlib
import json
import runpy
import sys
import time
from functools import lru_cache
from pathlib import Path
from unittest.mock import Mock

import pytest

from . import ifeval_panel, panel_receipt, two_sources, weight_roster
from . import panel_worker as worker
from .xrd_panel import blind_rows

REVISION = "c" * 40


@lru_cache
def inputs(panel):
    if panel == worker.TWO_SOURCES:
        return weight_roster.project(two_sources.build())
    if panel == worker.IFEVAL:
        return Path(panel.filename).read_bytes()
    rows = blind_rows(pilot=panel == worker.XRD_ADAPTER_PILOT)
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


@pytest.mark.parametrize(
    "panel,module",
    [
        (worker.XRD, "xrd"),
        (worker.XRD_ADAPTER_PILOT, "xrd_adapter"),
        (worker.IFEVAL, "ifeval"),
        (worker.TWO_SOURCES, "two_sources"),
    ],
)
def test_modal_scope(monkeypatch, tmp_path, panel, module):
    source = tmp_path / "inputs.jsonl"
    source.write_bytes(inputs(panel))
    monkeypatch.setenv("HALO_TWO_SOURCES_INPUT", str(source))
    if panel == worker.XRD_ADAPTER_PILOT:
        monkeypatch.delenv("HALO_XRD_INPUT", raising=False)
        monkeypatch.setenv("HALO_XRD_ADAPTER_INPUT", str(source))
    else:
        monkeypatch.setenv("HALO_XRD_INPUT", str(source))
    modal = Mock()
    modal.App.return_value.function.return_value = lambda f: f
    image = modal.Image.from_registry.return_value.entrypoint.return_value.env.return_value
    image.add_local_file.return_value = image
    image.add_local_dir.return_value = image
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.delitem(sys.modules, "competition.state_tracking.panel_modal", raising=False)
    runpy.run_module(f"competition.state_tracking.{module}_modal")
    modal.App.assert_called_once_with(f"rex-halo-{panel.label}", include_source=False)
    options = modal.App.return_value.function.call_args.kwargs
    assert options["gpu"] == "H200" and options["timeout"] == panel.timeout and options["startup_timeout"] == 420
    assert options["retries"] == 0 and options["max_containers"] == 1
    assert options["cpu"] == (4, 4) and options["memory"] == (16384, 65536)
    assert options["env"]["HF_HUB_OFFLINE"] == "1"
    mounts = [str(call.args[0]) for call in image.add_local_file.call_args_list]
    assert [name for name in mounts if not name.endswith(".py")] == [
        str(source.resolve() if panel != worker.IFEVAL else Path(panel.filename).resolve())
    ]
    assert not any(
        Path(name).name == "two_sources.py"
        or "xrd_panel" in name
        or "ifeval_panel" in name
        or Path(name).name.startswith("test_")
        for name in mounts
    )


def test_xrd_adapter_pilot_is_separate_from_the_main_panel():
    pilot = worker.XRD_ADAPTER_PILOT
    ids = worker.requests(pilot, inputs(pilot))
    assert len(ids) == 16 and pilot.cap == 768 and pilot.timeout == 3600
    assert not set(ids).intersection(worker.requests(worker.XRD, inputs(worker.XRD)))
    for panel, other in ((pilot, worker.XRD), (worker.XRD, pilot)):
        with pytest.raises(ValueError, match="Unregistered prompts"):
            worker.requests(panel, inputs(other))


@pytest.fixture(params=[worker.XRD, worker.IFEVAL, worker.TWO_SOURCES])
def simulation(tmp_path, monkeypatch, request):
    panel = request.param
    # Simulate an on-time launch even when the suite runs after the fieldwork window.
    clock = Mock(wraps=time)
    clock.time.return_value = worker.LATEST_START - 7200
    monkeypatch.setattr(worker, "time", clock)
    monkeypatch.setattr(worker.gym, "PROJECT", tmp_path)
    checkpoint = tmp_path / "checkpoints" / worker.gym.ADAPTERS["grpo"][0]
    checkpoint.mkdir(parents=True)
    for name in worker.WEIGHTS:
        (checkpoint / name).write_bytes(name.encode())
        monkeypatch.setitem(worker.WEIGHTS, name, hashlib.sha256(name.encode()).hexdigest())
    monkeypatch.setattr(worker.gym, "verify_host", lambda: None)
    data = inputs(panel)
    ids = worker.requests(panel, data)
    assert len(ids) == panel.count
    out = tmp_path / "evals" / panel.label
    committed = []

    def save():
        committed.append((out / "job.json").is_file())

    def infer(args, path, started, commit, **kwargs):
        assert committed and all(committed)
        limit = panel.arm_seconds[worker.ARMS.index(path.parent.name)] if panel.arm_seconds else panel.timeout
        assert kwargs == {"label": panel.label, "timeout": limit, "count": panel.count}
        assert args[args.index("--max-tokens") + 1] == str(panel.cap)
        assert args[args.index("--retries") + 1] == "1"
        assert ("--adapter" in args) == (path.parent.name == "grpo")
        fields = {
            "seed": 0,
            "error": None,
            "response": None,
            "reasoning": "test",
            "seconds": 0.01,
            "finish_reason": "length",
            "completion_tokens": panel.cap,
            "prompt_tokens": 24,
        }
        path.write_text("".join(json.dumps(dict(item_id=k, **fields)) + "\n" for k in ids))

    monkeypatch.setattr(worker.gym, "run_arm", infer)
    return panel, out, checkpoint, lambda: worker.measure(panel, REVISION, data, time.monotonic() - 4, save)


def test_immutable_collection(simulation):
    panel, out, _, run = simulation
    run()
    assert worker.audit(panel, out, REVISION)["pairs"] == panel.count
    with pytest.raises(FileExistsError):
        run()
    with pytest.raises(ValueError, match="registration"):
        worker.audit(panel, out, "f" * 40)
    with pytest.raises(ValueError, match="Unregistered"):
        worker.requests(panel, inputs(panel) + b"\n")


def test_no_inference_on_bad_processor(simulation):
    panel, out, checkpoint, run = simulation
    (checkpoint / "tokenizer.json").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="tokenizer"):
        run()
    assert (out / "failed.sha256").is_file() and not (out / "release").exists()
    with pytest.raises(FileExistsError):
        run()


@pytest.mark.parametrize("change", ["cap", "order", "missing", "prompt", "hash"])
def test_reject_invalid_archive(simulation, change):
    panel, out, _, run = simulation
    run()
    path = out / "grpo/replies.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if change == "cap":
        rows[0]["completion_tokens"] = panel.cap - 1
    elif change == "order":
        rows.reverse()
    elif change == "missing":
        rows.pop()
    else:
        rows[0]["prompt_tokens"] += 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    if change != "hash":
        (out / "finished.sha256").write_text(worker.receipt(out, worker.FILES))
    with pytest.raises(ValueError):
        worker.audit(panel, out, REVISION)


def test_late_launch_refused(simulation, monkeypatch):
    _, out, _, run = simulation
    monkeypatch.setattr(worker, "LATEST_START", 0)
    with pytest.raises(TimeoutError):
        run()
    assert not out.exists()


def test_wall_time_must_allow_both_arms(simulation):
    panel, out, _, run = simulation
    worker.time.time.return_value = worker.LATEST_START
    if panel == worker.IFEVAL:
        with pytest.raises(TimeoutError):
            run()
        assert not out.exists()
    else:
        run()
        assert worker.audit(panel, out, REVISION)["pairs"] == panel.count


def test_blind_receipt(simulation, tmp_path):
    panel, out, _, run = simulation
    run()
    raw = out / "release/replies.jsonl"
    rows = [json.loads(r) for r in raw.read_bytes().splitlines()]
    rows[0].update(
        response="untrusted answer",
        malformed="private parser excerpt",
        reasoning="private chain",
        first_token="private token",
    )
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "finished.sha256").write_text(worker.receipt(out, worker.FILES))
    before = panel_receipt.seal(panel, out, REVISION)
    assert "private" not in json.dumps(before) and "untrusted answer" not in json.dumps(before)
    target = tmp_path / "review"
    assert panel_receipt.seal(panel, out, REVISION, target) == before
    assert {p.name for p in target.iterdir()} == {"release.jsonl", "grpo.jsonl"}
    for path in target.iterdir():
        assert worker.sha256(path) == before["grader_sha256"][path.name]
        assert "private" not in path.read_text()
        assert len(path.read_bytes().splitlines()) == panel.count
    first = json.loads((target / "release.jsonl").read_bytes().splitlines()[0])
    assert first["malformed"] is True and first["response"] == "untrusted answer"
    assert set(first) == set(panel_receipt.FIELDS) | {"malformed"}
    with pytest.raises(FileExistsError):
        panel_receipt.seal(panel, out, REVISION, target)
    with pytest.raises(ValueError, match="outside"):
        panel_receipt.seal(panel, out, REVISION, out / "bad")


@pytest.mark.parametrize("fault", ["extra", "arm_extra", "link", "timing", "tools", "malformed"])
def test_receipt_rejects_bad_evidence(simulation, tmp_path, fault):
    panel, out, _, run = simulation
    run()
    if fault == "extra":
        (out / "unexpected").touch()
    elif fault == "arm_extra":
        (out / "release" / "unexpected").touch()
    elif fault == "link":
        target = tmp_path / "link"
        target.symlink_to(out, target_is_directory=True)
        out = target
    else:
        raw = out / "grpo/replies.jsonl"
        rows = [json.loads(r) for r in raw.read_bytes().splitlines()]
        rows[0].update(
            {"timing": {"seconds": 6.0}, "tools": {"tool_calls": [{}]}, "malformed": {"malformed": 42}}[fault]
        )
        raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / "finished.sha256").write_text(worker.receipt(out, worker.FILES))
    with pytest.raises(ValueError):
        panel_receipt.seal(panel, out, REVISION, tmp_path / "review")
    assert not (tmp_path / "review").exists()


def test_grader_projection_preserves_ifeval_readout(tmp_path, monkeypatch):
    monkeypatch.setattr(ifeval_panel, "follows", lambda expected, text: [text == "ok"])
    roster = [
        {"item_id": f"dummy-{index}", "expected": {"instruction_id_list": ["format:fixture"]}} for index in range(80)
    ]
    full, blind = [], []
    for shift in (0, 1):
        rows = []
        for index, item in enumerate(roster):
            mode = (index + shift) % 7
            rows.append(
                {
                    "item_id": item["item_id"],
                    "seed": 0,
                    "response": "wrong" if mode == 1 else "ok",
                    "finish_reason": "length" if mode == 2 else "stop",
                    "completion_tokens": 2048 if mode == 2 else 8,
                    "prompt_tokens": 9,
                    "error": None,
                    "malformed": "parser excerpt" if mode == 3 else None,
                    "reasoning": "internal",
                    "seconds": 1.0,
                }
            )
        path = tmp_path / f"{shift}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        blob, _ = panel_receipt.project(path)
        full.append(rows)
        blind.append(list(map(json.loads, blob.splitlines())))
    observed = ifeval_panel.readout(roster, *full)
    assert observed["verdict"] is not None and observed == ifeval_panel.readout(roster, *blind)


def test_recheck_grader_copy(simulation, tmp_path):
    panel, out, _, run = simulation
    run()
    dest = tmp_path / "final"
    record = panel_receipt.seal(panel, out, REVISION, grader=dest)
    assert not record["review_flags"]
    assert record == panel_receipt.seal(panel, out, REVISION, verify=dest)
    file = dest / "grpo.jsonl"
    original = file.read_bytes()
    file.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="differs"):
        panel_receipt.seal(panel, out, REVISION, verify=dest)
    file.unlink()
    alias = tmp_path / "external"
    alias.write_bytes(original)
    file.symlink_to(alias)
    with pytest.raises(ValueError, match="differs"):
        panel_receipt.seal(panel, out, REVISION, verify=dest)
    (dest / "private.json").touch()
    with pytest.raises(ValueError, match="inventory"):
        panel_receipt.seal(panel, out, REVISION, verify=dest)


def test_review_never_prints_or_edits_untrusted_text():
    inputs = [
        None,
        "fictional@example.org",
        "https://example.test/doc?token=synthetic",
        "<think>example",
        "/home/demo/a",
    ]
    payload = b"".join((json.dumps({"response": text}) + "\n").encode() for text in inputs)
    issues = panel_receipt.inspect({"release.jsonl": payload})
    assert [flag["line"] for flag in issues] == [2, 3, 4, 5]
    assert all(text not in json.dumps(issues) for text in inputs[1:])
    assert [json.loads(line)["response"] for line in payload.splitlines()] == inputs


def test_interrupted_receipt_has_no_answer_fields(simulation, monkeypatch, tmp_path):
    panel, out, _, run = simulation
    original = worker.gym.run_arm

    def interrupted(args, path, *rest, **kwargs):
        original(args, path, *rest, **kwargs)
        if path.parent.name == "grpo":
            path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:7]) + b'{"private":"torn')
            raise TimeoutError("synthetic failure")

    monkeypatch.setattr(worker.gym, "run_arm", interrupted)
    with pytest.raises(TimeoutError):
        run()
    receipt = panel_receipt.incomplete(panel, out, REVISION)
    assert receipt["status"] == "ungraded" and receipt["worker_failure_checksums_verified"]
    assert receipt["ordered_records"] == {"release": panel.count, "grpo": 7}
    assert receipt["unterminated_bytes"] == {"release": 0, "grpo": 16}
    assert "private" not in json.dumps(receipt) and "reasoning" not in json.dumps(receipt)
    with pytest.raises(ValueError):
        panel_receipt.seal(panel, out, REVISION, grader=tmp_path / "forbidden")
    assert not (tmp_path / "forbidden").exists()
    path = out / "grpo/replies.jsonl"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum"):
        panel_receipt.incomplete(panel, out, REVISION)
    (out / "failed.sha256").unlink()
    (out / "failed.json").unlink()
    local = panel_receipt.incomplete(panel, out, REVISION)
    assert not local["worker_failure_checksums_verified"]
    assert local["unterminated_bytes"]["grpo"] == 17
    assert local["retrieval_sha256"]["grpo/replies.jsonl"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="registration"):
        panel_receipt.incomplete(panel, out, "b" * 40)
    path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
    with pytest.raises(ValueError, match="prefix"):
        panel_receipt.incomplete(panel, out, REVISION)


def test_interruption_refuses_complete_archive_or_links(simulation, tmp_path):
    panel, out, _, run = simulation
    run()
    with pytest.raises(ValueError, match="completion"):
        panel_receipt.incomplete(panel, out, REVISION)
    for name in ("finished.sha256", "finished.json"):
        (out / name).unlink()
    path = out / "release/replies.jsonl"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Second arm"):
        panel_receipt.incomplete(panel, out, REVISION)
    path.unlink()
    path.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError, match="Linked"):
        panel_receipt.incomplete(panel, out, REVISION)


def test_final_fields_preserve_two_source_contrasts(tmp_path):
    from . import two_sources_recount  # noqa: PLC0415

    requests = list(map(json.loads, inputs(worker.TWO_SOURCES).splitlines()))
    layout = two_sources_recount.layout(requests)
    full, projected = [], []
    for shift in (0, 1):
        rows = []
        for i, request in enumerate(requests):
            uid = request["item_id"]
            mode = (i + shift) % 13
            rows.append(
                {
                    "item_id": uid,
                    "seed": 0,
                    "error": None,
                    "response": None if mode == 1 else "0" if mode == 2 else " " + layout[uid]["answer"] + "\n",
                    "completion_tokens": 768 if mode == 3 else 200 + i + shift,
                    "prompt_tokens": 300 + i,
                    "finish_reason": "length" if mode == 3 else "stop",
                    "malformed": "private parser detail" if mode == 4 else None,
                    "seconds": 0.1,
                    "reasoning": "private scratchpad",
                }
            )
        path = tmp_path / f"mock-{shift}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        blob, _ = panel_receipt.project(path)
        assert b"private" not in blob
        full.append(rows)
        projected.append(list(map(json.loads, blob.splitlines())))
    report = two_sources_recount.recount(requests, *full)
    assert len(report["contrast_without_each_program"]) == 10
    assert report == two_sources_recount.recount(requests, *projected)
