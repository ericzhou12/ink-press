"""CPU-only checks of the variable-loop collector; no model files or external services are used."""

import hashlib
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import varloop_collect as collector
from .varloop_reading import roster_bytes


def test_inputs_use_the_pinned_key_free_roster(tmp_path):
    path = tmp_path / "inputs.jsonl"
    original = roster_bytes()
    path.write_bytes(original)
    items = collector.load_inputs(path)
    assert len(items) == 64 and len({item["item_id"] for item in items}) == 64
    assert all(set(item) == {"item_id", "messages"} for item in items)
    assert collector.REVISION == "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
    for changed in (original.replace(b"Return only the value.", b"Return the value.", 1), original + b"\n"):
        path.write_bytes(changed)
        with pytest.raises(ValueError):
            collector.load_inputs(path)


@pytest.mark.parametrize("depth", (1, 2, 3))
def test_observation_uses_physical_layer_order_and_distinct_cache_slots(depth):
    # Calculated from the physical blocks, independently of the collector's expected_route helper.
    visits = [*range(6), *(list(range(6, 18)) * depth), *range(18, 24)]
    # Extra loop visits have separate slots *after* the original 24; post-core layers keep slots 18..23.
    slots = [*range(18), *range(24, 24 + 12 * (depth - 1)), *range(18, 24)]
    assert collector.expected_route(depth) == visits
    collector.verify_route(depth, visits, slots)
    # Equal totals can still mean a different model path; an advertised depth alone is insufficient.
    switched = visits.copy()
    switched[6], switched[7] = switched[7], switched[6]
    swapped_slots = slots.copy()
    swapped_slots[6], swapped_slots[7] = swapped_slots[7], swapped_slots[6]
    for wrong_visits, wrong_slots in ((switched, slots), (visits[:-1], slots[:-1]), (visits, swapped_slots)):
        with pytest.raises((RuntimeError, ValueError)):
            collector.verify_route(depth, wrong_visits, wrong_slots)


def test_false_three_pass_claim_is_rejected_by_observed_prefill():
    callbacks = []
    hook = Mock()

    def register(callback):
        callbacks.append(callback)
        return hook

    layers = [SimpleNamespace(register_forward_pre_hook=register) for _ in range(24)]

    class FakeModel:
        config = SimpleNamespace(text_config=SimpleNamespace(loop_num_passes=3))
        model = SimpleNamespace(language_model=SimpleNamespace(layers=layers))

        def forward(self, *, cache, **kwargs):
            for slot, callback in enumerate(callbacks):
                callback(layers[slot], ())
                cache.update(None, None, slot)

        __call__ = forward

    torch = SimpleNamespace(tensor=Mock(), ones_like=Mock(), inference_mode=nullcontext, cuda=Mock())
    cache = Mock(update=Mock())
    observed = {}
    with pytest.raises(ValueError, match="Observed"):
        collector.trace_prefill(FakeModel(), torch, lambda **kw: cache, (17, 18), 3, observed)
    assert observed == {"physical_layer_ids": list(range(24)), "cache_update_indices": list(range(24))}
    assert hook.remove.call_count == 24


def test_wrong_checkpoint_rejected_before_file_or_weight_access(tmp_path):
    cache = tmp_path / "models--thinkingmachines--TML-d24-varloop-research" / "snapshots"
    for path in (
        cache / "main",
        tmp_path / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / collector.REVISION,
    ):
        with pytest.raises(ValueError, match="identity or revision"):
            collector.verify_snapshot(path)
    pinned = cache / collector.REVISION
    pinned.mkdir(parents=True)
    (pinned / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="alternate"):
        collector.verify_snapshot(pinned)
    config = {
        "model_type": "inkling2_loop",
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 24,
            "loop_config": {"is_varloop": False, "core_start": 6, "core_end": 18, "num_passes": 3},
        },
    }
    with pytest.raises(ValueError, match="variable-loop research"):
        collector.verify_checkpoint_config(config)
    config["text_config"]["loop_config"]["is_varloop"] = True
    collector.verify_checkpoint_config(config)


def test_single_attempt_preserves_partial_answers_and_rejects_replay(tmp_path):
    path = tmp_path / "one.jsonl"
    inputs = {"first": ((11, 12), "digest1"), "second": ((13,), "digest2"), "third": ((14,), "digest3")}
    reply = {"response": "teal", "finish_reason": "stop", "completion_tokens": 3, "seconds": 0.8}
    responder = Mock(side_effect=[reply, RuntimeError("failure details private")])
    with pytest.raises(RuntimeError):
        collector.collect_depth(1, inputs, path, responder)
    saved = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert [(r["item_id"], r["seed"], r["passes"], r["attempt"]) for r in saved] == [
        ("first", 0, 1, 1),
        ("second", 0, 1, 1),
    ]
    assert [r["prompt_ids_sha256"] for r in saved] == ["digest1", "digest2"]
    assert saved[0]["response"] == "teal" and saved[0]["error"] is None
    assert saved[1]["error"] == "RuntimeError" and saved[1]["finish_reason"] is None
    assert saved[1].get("seconds") is None and saved[1].get("completion_tokens") is None
    with pytest.raises(FileExistsError):
        collector.collect_depth(1, inputs, path, responder)
    assert responder.call_count == 2 and len(path.read_bytes().splitlines()) == 2


def test_valid_snapshot_path_still_requires_exact_weight_and_tokenizer_bytes(tmp_path, monkeypatch):
    snapshot = tmp_path / "models--thinkingmachines--TML-d24-varloop-research" / "snapshots" / collector.REVISION
    snapshot.mkdir(parents=True)
    config = json.dumps(
        {
            "model_type": "inkling2_loop",
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 24,
                "loop_config": {"is_varloop": True, "core_start": 6, "core_end": 18, "num_passes": 3},
            },
        }
    ).encode()
    index_name = "model.safetensors.index.json"
    index = json.dumps({"weight_map": {"test.weight": collector.WEIGHTS}}).encode()
    (snapshot / index_name).write_bytes(index)
    (snapshot / "config.json").write_bytes(config)
    (snapshot / collector.WEIGHTS).write_bytes(b"tiny test data")
    (snapshot / "tokenizer.json").write_bytes(b"{}")
    monkeypatch.setattr(
        collector, "BLOBS", {index_name: hashlib.sha1(f"blob {len(index)}\0".encode() + index).hexdigest()}
    )
    monkeypatch.setattr(collector, "CONFIG_SHA256", hashlib.sha256(config).hexdigest())
    monkeypatch.setattr(collector, "WEIGHTS_SHA256", hashlib.sha256(b"tiny test data").hexdigest())
    monkeypatch.setattr(collector, "TOKENIZER_SHA256", hashlib.sha256(b"{}").hexdigest())
    collector.verify_snapshot(snapshot)
    for name in (collector.WEIGHTS, "tokenizer.json"):
        target = snapshot / name
        original = target.read_bytes()
        target.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="snapshot file mismatch"):
            collector.verify_snapshot(snapshot)
        target.write_bytes(original)


def test_direct_answer_distinguishes_normal_cap_and_malformed_frames():
    tokens = {11: "slate", 12: "<|spurious_marker|>"}
    tokenizer = SimpleNamespace(decode=lambda ids, **_: "".join(tokens[token] for token in ids))
    end_message, end_turn = 97, 98
    for ids, expected in (
        ([11, 97, 98], ("slate", "stop", False)),
        ([11], ("slate", "length", False)),
        ([11, 98], (None, "stop", True)),
        ([12, 97, 98], (None, "stop", True)),
    ):
        assert collector.direct_answer(tokenizer, ids, end_message, end_turn) == expected


def test_startup_failure_preserves_manifest_without_model_measurements(tmp_path, monkeypatch):
    inputs, out = tmp_path / "inputs.jsonl", tmp_path / "new-run"
    inputs.write_bytes(roster_bytes())
    monkeypatch.setattr(sys, "argv", ["collector", "--run", "--inputs", str(inputs), "--out", str(out)])
    fake = Mock(side_effect=RuntimeError("mock GPU unavailable"))
    monkeypatch.setattr(collector, "run", fake)
    with pytest.raises(RuntimeError):
        collector.main()
    report = json.loads((out / "run.json").read_bytes())
    assert report["status"] == "stopped" and report["revision"] == collector.REVISION
    assert report["total_seconds"] >= 0 and report["depths"] == {}
    assert not list(out.glob("*.jsonl"))
    with pytest.raises(FileExistsError):
        collector.main()
    assert fake.call_count == 1
