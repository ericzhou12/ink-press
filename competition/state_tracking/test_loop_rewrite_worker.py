"""Offline CPU checks for LOOP-REWRITE-1 using simulated layers, token IDs and generation."""

import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import loop_rewrite_worker as worker

INPUTS = Path(__file__).parent / "results/loop-rewrite-1/inputs.jsonl"
MARKERS = {
    "<|message_model|>": 200001,
    "<|content_text|>": 200004,
    "<|end_message|>": 200010,
    "<|content_model_end_sampling|>": 200006,
    "<|endoftext|>": 199999,
}


def processor():
    tokenizer = SimpleNamespace(
        convert_tokens_to_ids=MARKERS.get,
        convert_ids_to_tokens={v: k for k, v in MARKERS.items()}.get,
        encode=lambda text, **_: list(text.encode()),
        decode=lambda ids, **_: bytes(ids).decode(),
    )

    def render(messages, *, tokenize, add_generation_prompt, reasoning_effort):
        assert not tokenize and add_generation_prompt and reasoning_effort == "none"
        return (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            "<|message_user|><|content_text|>" + messages[0]["content"] + "<|end_message|>"
        )

    return SimpleNamespace(tokenizer=tokenizer, apply_chat_template=render)


def test_pinned_roster_and_render(tmp_path):
    rows = worker.load_inputs(INPUTS)
    assert len(rows) == 48
    inputs, _ = worker.prepare_inputs(processor(), rows, {})
    assert list(inputs) == [row["item_id"] for row in rows]
    assert all(ids[-2:] == (200001, 200004) for ids, _ in inputs.values())
    changed = tmp_path / "changed.jsonl"
    changed.write_bytes(INPUTS.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        worker.load_inputs(changed)
    with pytest.raises(ValueError, match="preflight"):
        worker.prepare_inputs(processor(), rows[::-1], {})


def fake_torch():
    return SimpleNamespace(
        tensor=lambda rows, **_: rows,
        ones_like=Mock(),
        inference_mode=nullcontext,
        manual_seed=Mock(),
        bfloat16="bfloat16",
        version=SimpleNamespace(cuda="fake"),
        __version__="fake",
        cuda=Mock(
            is_available=Mock(return_value=True),
            device_count=Mock(return_value=1),
            get_device_properties=Mock(return_value=SimpleNamespace(name="NVIDIA H200", total_memory=10)),
        ),
    )


def fake_model(config, replies, *, fault=None):
    hooks = []
    layers = [SimpleNamespace(register_forward_pre_hook=lambda fn: hooks.append(fn) or Mock()) for _ in range(24)]
    depth = config.text_config.loop_num_passes

    class Model:
        def forward(self, *, past_key_values, **kwargs):
            for pos in range(12 + 12 * depth):
                layer = pos if pos < 6 else 6 + ((pos - 6) % 12)
                slot = pos if pos < 18 else pos + 6
                if pos >= 6 + 12 * depth:
                    slot = layer = pos - 12 * (depth - 1)
                if pos == 65 and fault == "layer":
                    layer = 6
                if pos == 65 and fault == "cache":
                    slot = 6
                hooks[layer](layers[layer], ())
                past_key_values.update(None, None, slot)

        __call__ = forward

        def generate(self, input_ids, **opts):
            replies.append((depth, input_ids[0], opts))
            result = [*input_ids[0], 65, 200010, 200006]

            class Output:
                shape = (1, len(result))

                def __getitem__(self, index):
                    return SimpleNamespace(tolist=lambda: result[index[1]])

            return Output()

    model = Model()
    model.eval = lambda: model
    model.config = config
    model.model = SimpleNamespace(language_model=SimpleNamespace(config=config.text_config, layers=layers))
    model.parameters = lambda: [SimpleNamespace(dtype="bfloat16")]
    return model


def config():
    return SimpleNamespace(
        text_config=SimpleNamespace(
            num_hidden_layers=24,
            loop_layer_index_start=6,
            loop_layer_index_end=18,
            loop_num_passes=3,
            _attn_implementation="sdpa",
        )
    )


@pytest.mark.parametrize("fault", ["layer", "cache"])
def test_fifth_pass_corruption_rejected_and_native_policy_restored(fault):
    cfg = config()
    cfg.text_config.loop_num_passes = 5
    trace = {}
    model = fake_model(cfg, [], fault=fault)
    with pytest.raises(ValueError, match="Observed"):
        worker.trace_prefill(model, fake_torch(), Mock(), (17,), 5, trace)
    assert len(trace["physical_layer_ids"]) == len(trace["cache_update_indices"]) == 72
    with pytest.raises(ValueError, match="Pilot"):
        worker.native.expected_route(5)


def test_full_offline_panel_and_replay(tmp_path, monkeypatch):
    snapshot = tmp_path / "snapshot"
    out = tmp_path / "run"
    args = ["--snapshot", str(snapshot), "--inputs", str(INPUTS), "--out", str(out)]
    verify = Mock()
    monkeypatch.setattr(worker.native, "verify_snapshot", verify)
    replies = []

    def load(path, **kw):
        assert path == snapshot and kw["local_files_only"] and kw["token"] is False
        verify.assert_called_once_with(snapshot)
        return fake_model(kw["config"], replies)

    transformers = SimpleNamespace(
        __version__="fake",
        AutoProcessor=Mock(from_pretrained=Mock(return_value=processor())),
        AutoConfig=Mock(from_pretrained=Mock(side_effect=lambda *a, **kw: config())),
        Inkling2LoopForConditionalGeneration=SimpleNamespace(from_pretrained=load),
        DynamicCache=Mock(),
    )
    for key in ("HF_HUB_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch())
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    worker.main(args)
    report = json.loads((out / "run.json").read_bytes())
    assert report["status"] == "complete" and report["depth_order"] == [1, 3, 5]
    assert [d for d, _, _ in replies] == [d for d in (1, 3, 5) for _ in range(48)]
    for i, (_, ids, opts) in enumerate(replies):
        assert ids == replies[i % 48][1]
        assert opts["do_sample"] is False and opts["num_beams"] == 1 and opts["max_new_tokens"] == 64
        assert opts["use_cache"] and "past_key_values" not in opts and opts["eos_token_id"] == 200006
    for depth, filename in ((1, "one.jsonl"), (3, "three.jsonl"), (5, "five.jsonl")):
        state = report["depths"][str(depth)]
        assert len(set(state["prefill"]["cache_update_indices"])) == 12 + 12 * depth
        raw = (out / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == state["output_sha256"]
        rows = list(map(json.loads, raw.splitlines()))
        assert [r["item_id"] for r in rows] == [r["item_id"] for r in worker.load_inputs(INPUTS)]
        assert all(r["response"] == "A" and r["finish_reason"] == "stop" and not r["malformed"] for r in rows)
    with pytest.raises(FileExistsError):
        worker.main(args)
    assert len(replies) == 144


def test_partial_run_stops_and_preserves_attempt(tmp_path, monkeypatch):
    out = tmp_path / "run"
    args = ["--snapshot", "unused", "--inputs", str(INPUTS), "--out", str(out)]
    monkeypatch.setattr(worker, "run", Mock(side_effect=RuntimeError("private details")))
    with pytest.raises(RuntimeError):
        worker.main(args)
    report = json.loads((out / "run.json").read_bytes())
    assert report["status"] == "stopped" and report["error"] == "RuntimeError"
    assert "private details" not in str(report)
    with pytest.raises(FileExistsError):
        worker.main(args)
