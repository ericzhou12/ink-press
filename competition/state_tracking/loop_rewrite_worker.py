"""Collect the frozen LOOP-REWRITE-1 panel offline on one H200, without answer keys or grading."""

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

from competition.role_conflict import varloop_collect as native

INPUT_SHA256 = "5724888aa6ab09aefa10c50655f06962c85cd60facbe5e01103061752534880f"
# Independently rendered with the pinned chat_template.jinja at effort none plus the direct text opener.
RENDER_SHA256 = "a8cd6873f763a33414e0837a51704b057a6ea3e91975c3c93de1febe9e81ff49"
DEPTHS = {1: "one.jsonl", 3: "three.jsonl", 5: "five.jsonl"}


def load_inputs(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != INPUT_SHA256:
        raise ValueError("Expected the frozen LOOP-REWRITE-1 input SHA-256.")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 48 or [r["item_id"] for r in rows] != sorted({r["item_id"] for r in rows}):
        raise ValueError("Expected 48 distinct IDs in file order.")
    for row in rows:
        messages = row["messages"]
        if (
            set(row) != {"item_id", "messages"}
            or len(messages) != 1
            or set(messages[0]) != {"role", "content"}
            or messages[0]["role"] != "user"
            or not isinstance(messages[0]["content"], str)
        ):
            raise ValueError("Each item must contain only its ID and one user text message.")
    return rows


def prepare_inputs(processor, rows, report):
    tokenizer = processor.tokenizer
    opener = [native.token_id(tokenizer, v) for v in ("<|message_model|>", "<|content_text|>")]
    end_message, end_turn, pad = [
        native.token_id(tokenizer, v) for v in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>")
    ]
    if opener != [200001, 200004] or (end_message, end_turn, pad) != (200010, 200006, 199999):
        raise ValueError("Pinned direct generation markers changed.")
    inputs, renders = native.encode_items(processor, rows, opener)
    digest = hashlib.sha256("".join(f"{key} {value}\n" for key, value in renders.items()).encode()).hexdigest()
    if digest != RENDER_SHA256 or list(inputs) != list(renders):
        raise ValueError("Rendered prompts or order differ from the pinned preflight.")
    report.update(
        rendered_with_opener_manifest_sha256=digest,
        rendered_prompt_sha256=renders,
        prompt_ids_sha256={k: v[1] for k, v in inputs.items()},
        prompt_hash_encoding="little-endian int64",
        opener_ids=opener,
        stop_id=end_turn,
        end_message_id=end_message,
        pad_id=pad,
    )
    return inputs, {"end_message": end_message, "end_turn": end_turn, "pad": pad}


def expected_route(depth):
    if type(depth) is not int or depth not in DEPTHS:
        raise ValueError("LOOP-REWRITE-1 requires one, three or five passes.")
    return [*range(6), *(list(range(6, 18)) * depth), *range(18, 24)]


def trace_prefill(model, torch, dynamic_cache, ids, depth, record):
    # The earlier pilot limits its expected route to 1/2/3. Supply this panel's route only during
    # the single-threaded observation. Its layer hooks, cache observer and exact slot check stay intact.
    with patch.object(native, "expected_route", expected_route):
        native.trace_prefill(model, torch, dynamic_cache, ids, depth, record)


def run(args, rows, report):
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU.")
    props = torch.cuda.get_device_properties(0)
    if "H200" not in props.name or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected a single bf16-capable H200.")
    if native.CAP != 64 or native.REVISION != "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c":
        raise ValueError("The shared generation cap or revision changed.")
    report.update(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        gpu=props.name,
        gpu_memory_bytes=props.total_memory,
        cuda=torch.version.cuda,
        stage="verify local snapshot",
    )
    native.save_status(args.out, report)
    native.verify_snapshot(args.snapshot)
    local = {"local_files_only": True, "token": False}
    processor = transformers.AutoProcessor.from_pretrained(args.snapshot, trust_remote_code=False, **local)
    inputs, markers = prepare_inputs(processor, rows, report)
    torch.manual_seed(0)
    for depth, filename in DEPTHS.items():
        state = report["depths"][str(depth)] = {}
        report["stage"] = f"load at {depth} passes"
        native.save_status(args.out, report)
        config = transformers.AutoConfig.from_pretrained(args.snapshot, trust_remote_code=False, **local)
        config.text_config.loop_num_passes = depth
        start = time.monotonic()
        model = transformers.Inkling2LoopForConditionalGeneration.from_pretrained(
            args.snapshot,
            config=config,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            use_safetensors=True,
            **local,
        ).eval()
        try:
            text = model.config.text_config
            if (
                text.num_hidden_layers,
                text.loop_layer_index_start,
                text.loop_layer_index_end,
                text.loop_num_passes,
                model.model.language_model.config.loop_num_passes,
            ) != (24, 6, 18, depth, depth):
                raise ValueError("Loaded architecture or pass count changed.")
            torch.cuda.synchronize()
            state.update(
                load_seconds=time.monotonic() - start,
                configured_passes=text.loop_num_passes,
                parameter_dtypes=sorted({str(p.dtype) for p in model.parameters()}),
                attention_implementation=text._attn_implementation,
                prefill={},
            )
            if any(state[k] != report["depths"]["1"][k] for k in ("parameter_dtypes", "attention_implementation")):
                raise ValueError("Model dtype or attention implementation changed across depths.")
            report["stage"] = f"verify prefill at {depth} passes"
            native.save_status(args.out, report)
            trace_prefill(
                model, torch, transformers.DynamicCache, next(iter(inputs.values()))[0], depth, state["prefill"]
            )
            report["stage"] = f"collect at {depth} passes"
            native.save_status(args.out, report)
            start = time.monotonic()
            path = args.out / filename
            native.collect_depth(
                depth, inputs, path, partial(native.generate_reply, model, processor.tokenizer, torch, **markers)
            )
            state.update(collection_seconds=time.monotonic() - start, completed=len(inputs))
            state["output_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="Local pinned Hugging Face snapshot directory.")
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New directory. An existing path rejects replay.")
    args = parser.parse_args(argv)
    rows = load_inputs(args.inputs)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "study": "LOOP-REWRITE-1",
        "status": "in_progress",
        "stage": "check runtime",
        "model": native.MODEL,
        "revision": native.REVISION,
        "input_sha256": INPUT_SHA256,
        "weights_sha256": native.WEIGHTS_SHA256,
        "tokenizer_sha256": native.TOKENIZER_SHA256,
        "config_sha256": native.CONFIG_SHA256,
        "seed": 0,
        "generation": "greedy",
        "reasoning_effort": "none",
        "use_cache": True,
        "max_new_tokens": native.CAP,
        "requested_dtype": "bfloat16",
        "python": platform.python_version(),
        "depth_order": list(DEPTHS),
        "depths": {},
    }
    started = time.monotonic()
    native.save_status(args.out, report)
    try:
        run(args, rows, report)
        report.update(status="complete", stage="all three depths collected")
    except BaseException as exc:
        report.update(status="stopped", error=type(exc).__name__)
        raise
    finally:
        report["total_seconds"] = time.monotonic() - started
        native.save_status(args.out, report)


if __name__ == "__main__":
    main()
