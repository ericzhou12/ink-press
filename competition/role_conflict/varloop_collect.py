"""Collect VARLOOP-READ-1 on a single CUDA GPU using the pinned public research model."""

import argparse
import gc
import hashlib
import inspect
import json
import platform
import struct
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

MODEL = "thinkingmachines/TML-d24-varloop-research"
REVISION = "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
INPUT_SHA256 = "3b0135e0566aa8cbd517df29b0b36e23033e5ba009a2ea992eb06f02c5696e05"
CONFIG_SHA256 = "32a0abdfa3deb7bf6da7f411570cb7828dca4db569205d6ec04e52ce97fd9c9f"
WEIGHTS = "model-00001-of-00001.safetensors"
WEIGHTS_SHA256 = "79e60b65c4f2a2a5acdb8e3c7b6994bf00da5477f45d18027afbfad752a64595"
TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
CAP = 64
DEPTHS = ((1, "one.jsonl"), (2, "two.jsonl"), (3, "three.jsonl"))
# Git blob IDs in the pinned Hub tree. The two LFS file contents have SHA-256 digests above.
BLOBS = {
    "chat_template.jinja": "f63f1a7c4ab30ce9c586f249f66bdb14cb34b5bf",
    "generation_config.json": "1b5d49d129001d2be58c2f254bfae3221eab6d96",
    "hf_quant_config.json": "ec915fa4d2b07bfe26240f71e981d34778022baf",
    "model.safetensors.index.json": "3b835a38066039133931b604a0734dfae89a644e",
    "processor_config.json": "0e6df76a75a15f8af795dc08346dad6741f6421e",
    "special_tokens_map.json": "e4fe9735b528be1c630eb832d655fc8c4c2c309f",
    "tokenizer_config.json": "abf8fb60451e6c33d2cfa3c4dfab9f8c1e7516aa",
}


def load_inputs(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != INPUT_SHA256:
        raise ValueError("Input roster differs from the frozen SHA-256.")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 64 or len({row["item_id"] for row in rows}) != 64:
        raise ValueError("Expected 64 distinct input IDs.")
    for item in rows:
        messages = item["messages"]
        if (
            set(item) != {"item_id", "messages"}
            or len(messages) != 1
            or set(messages[0]) != {"role", "content"}
            or messages[0]["role"] != "user"
            or not isinstance(messages[0]["content"], str)
        ):
            raise ValueError("Expected one ordinary text message per item.")
    return rows


def verify_checkpoint_config(raw_config):
    text = raw_config["text_config"]
    loop = text["loop_config"]
    if (
        raw_config.get("model_type") != "inkling2_loop"
        or raw_config.get("architectures") != ["Inkling2LoopForConditionalGeneration"]
        or text.get("num_hidden_layers") != 24
        or loop.get("is_varloop") is not True
        or (loop.get("core_start"), loop.get("core_end"), loop.get("num_passes")) != (6, 18, 3)
    ):
        raise ValueError("Expected the pinned variable-loop research architecture and default schedule.")


def verify_snapshot(path):
    if (
        path.name != REVISION
        or path.parent.name != "snapshots"
        or path.parent.parent.name != "models--thinkingmachines--TML-d24-varloop-research"
    ):
        raise ValueError("Unexpected model snapshot identity or revision.")
    if any((path / name).exists() for name in ("model.safetensors", "adapter_config.json")):
        raise ValueError("Unexpected alternate single-file model or adapter in the pinned snapshot.")
    config = (path / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("Research configuration digest mismatch.")
    verify_checkpoint_config(json.loads(config))
    for name, digest in BLOBS.items():
        data = (path / name).read_bytes()
        git_blob = f"blob {len(data)}\0".encode() + data
        if hashlib.sha1(git_blob).hexdigest() != digest:
            raise ValueError(f"Pinned snapshot file mismatch: {name}")
    index = json.loads((path / "model.safetensors.index.json").read_bytes())
    if set(index["weight_map"].values()) != {WEIGHTS}:
        raise ValueError("Expected the single official model shard.")
    for name, digest in [(WEIGHTS, WEIGHTS_SHA256), ("tokenizer.json", TOKENIZER_SHA256)]:
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Pinned snapshot file mismatch: {name}")


def expected_route(depth):
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError("Pilot supports depths 1, 2 and 3.")
    return [*range(6), *(list(range(6, 18)) * depth), *range(18, 24)]


def verify_route(depth, physical, cache_indices):
    if physical != expected_route(depth) or cache_indices != [
        *range(18),
        *range(24, 24 + 12 * (depth - 1)),
        *range(18, 24),
    ]:
        raise ValueError("Observed physical layer sequence or cache addresses differ from requested depth.")


def trace_prefill(model, torch, dynamic_cache, ids, depth, trace_record=None):
    stack = model.model.language_model.layers
    if len(stack) != 24:
        raise ValueError("Expected 24 physical text layers.")
    physical, cache_indices, hooks = [], [], []
    cache = dynamic_cache(config=model.config.text_config)
    original = cache.update
    if trace_record is None:
        trace_record = {}
    trace_record.update(physical_layer_ids=physical, cache_update_indices=cache_indices)

    def update(keys, values, layer_idx, *args, **kwargs):
        cache_indices.append(layer_idx)
        return original(keys, values, layer_idx, *args, **kwargs)

    # Observe the actual KV updates, alongside a distinct hook for every physical layer.
    try:
        for index, layer in enumerate(stack):
            hooks.append(layer.register_forward_pre_hook(lambda _layer, _args, idx=index: physical.append(idx)))
        inputs = torch.tensor([ids], device="cuda:0")
        cache_arg = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        with patch.object(cache, "update", new=update), torch.inference_mode():
            model(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                use_cache=True,
                logits_to_keep=1,
                **{cache_arg: cache},
            )
            torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    verify_route(depth, physical, cache_indices)
    return trace_record


def token_id(tokenizer, marker):
    result = tokenizer.convert_tokens_to_ids(marker)
    if type(result) is not int or tokenizer.convert_ids_to_tokens(result) != marker:
        raise ValueError(f"Missing native marker {marker}.")
    return result


def encode_items(processor, rows, opener):
    tokenizer = processor.tokenizer
    encoded, rendered_hashes = {}, {}
    for item in rows:
        name, messages = item["item_id"], item["messages"]
        opts = {"add_generation_prompt": True, "reasoning_effort": "none"}
        text = processor.apply_chat_template(messages, tokenize=False, **opts)
        user_frame = "<|message_user|><|content_text|>" + messages[0]["content"] + "<|end_message|>"
        if (
            not isinstance(text, str)
            or text.count(user_frame) != 1
            or "Thinking effort level: 0<|end_message|>" not in text
            or "<|message_model|>" in text
        ):
            raise ValueError("Native direct-answer chat render mismatch.")
        ids = tuple(tokenizer.encode(text, add_special_tokens=False)) + tuple(opener)
        if tokenizer.decode(list(ids[:-2]), skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError("Native direct-answer chat token round trip mismatch.")
        token_hash = hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()
        encoded[name] = (ids, token_hash)
        rendered_hashes[name] = hashlib.sha256(
            (text + "<|message_model|><|content_text|>").encode("utf-8")
        ).hexdigest()
    return encoded, rendered_hashes


def direct_answer(tokenizer, completion, end_message, end_turn):
    stopped = bool(completion) and completion[-1] == end_turn
    finish = "stop" if stopped else "length"
    if stopped and (len(completion) < 2 or completion[-2] != end_message):
        return None, finish, True
    content = completion[:-2] if stopped else completion
    text = tokenizer.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if "<|" in text or "|>" in text:
        return None, finish, True
    return text, finish, False


def generate_reply(model, tokenizer, torch, ids, end_message, end_turn, pad):
    tensor = torch.tensor([ids], device="cuda:0")
    torch.cuda.synchronize()
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            input_ids=tensor,
            attention_mask=torch.ones_like(tensor),
            use_cache=True,
            do_sample=False,
            num_beams=1,
            max_new_tokens=CAP,
            eos_token_id=end_turn,
            pad_token_id=pad,
            temperature=None,
            top_k=None,
            top_p=None,
        )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    generated = output[0, len(ids) :].tolist()
    if output.shape[0] != 1 or not 0 < len(generated) <= CAP or output[0, : len(ids)].tolist() != list(ids):
        raise ValueError("Invalid generation prefix, shape or length.")
    if len(generated) < CAP and generated[-1] != end_turn:
        raise ValueError("Generation stopped before the cap without the native stop token.")
    text, finish, malformed = direct_answer(tokenizer, generated, end_message, end_turn)
    return {
        "response": text,
        "finish_reason": finish,
        "malformed": malformed,
        "completion_tokens": len(generated),
        "generated_ids": generated,
        "seconds": elapsed,
    }


def collect_depth(depth, inputs, output_path, respond):
    with output_path.open("x", encoding="utf-8") as sink:
        for item_id, (ids, prompt_hash) in inputs.items():
            row = {
                "item_id": item_id,
                "seed": 0,
                "passes": depth,
                "attempt": 1,
                "prompt_ids_sha256": prompt_hash,
                "prompt_tokens_including_opener": len(ids),
                "error": None,
            }
            try:
                row.update(respond(ids))
            except Exception as exc:
                row.update(response=None, finish_reason=None, error=type(exc).__name__)
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                raise
            sink.write(json.dumps(row) + "\n")
            sink.flush()


def save_status(out, report):
    temp = out / "run.tmp"
    temp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temp.replace(out / "run.json")


def run(args, rows, report):
    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoProcessor,
        DynamicCache,
        Inkling2LoopForConditionalGeneration,
    )

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU to this process.")
    props = torch.cuda.get_device_properties(0)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected GPU must support bf16.")
    report.update(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        gpu=props.name,
        gpu_memory_bytes=props.total_memory,
        cuda=torch.version.cuda,
    )
    report["stage"] = "resolve and verify pinned public snapshot"
    save_status(args.out, report)
    snapshot = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            token=False,
            local_files_only=not args.allow_download,
            allow_patterns=[*BLOBS, "config.json", "tokenizer.json", WEIGHTS],
        )
    )
    verify_snapshot(snapshot)
    local = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(snapshot, **local)
    tokenizer = processor.tokenizer
    opener = [token_id(tokenizer, v) for v in ("<|message_model|>", "<|content_text|>")]
    end_message, end_turn, pad = [
        token_id(tokenizer, v) for v in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>")
    ]
    if opener != [200001, 200004] or (end_message, end_turn, pad) != (200010, 200006, 199999):
        raise ValueError("Native opener, end-message, end-turn or padding token differs from pinned tokenizer.")
    inputs, renders = encode_items(processor, rows, opener)
    full_render_digest = hashlib.sha256(
        "".join(f"{item} {digest}\n" for item, digest in renders.items()).encode()
    ).hexdigest()
    if full_render_digest != "4f5794b075b08a8d0359ccd59c45c5ad2d8ae461ef54668f456504e1c59c2d0d":
        raise ValueError("Rendered prompts with opener differ from independent preflight.")
    report["rendered_with_opener_manifest_sha256"] = full_render_digest
    report.update(
        opener_ids=opener,
        stop_id=end_turn,
        rendered_prompt_sha256=renders,
        prompt_ids_sha256={k: v[1] for k, v in inputs.items()},
        prompt_hash_encoding="little-endian int64",
    )
    torch.manual_seed(0)
    for depth, filename in DEPTHS:
        config = AutoConfig.from_pretrained(snapshot, **local)
        # Override only after the checkpoint's nested loop_config has been normalized.
        config.text_config.loop_num_passes = depth
        state = report["depths"][str(depth)] = {}
        report["stage"] = f"load at {depth} passes"
        save_status(args.out, report)
        loaded_at = time.monotonic()
        model = Inkling2LoopForConditionalGeneration.from_pretrained(
            snapshot,
            config=config,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            use_safetensors=True,
        ).eval()
        try:
            actual = model.config.text_config
            if (
                actual.num_hidden_layers,
                actual.loop_layer_index_start,
                actual.loop_layer_index_end,
                actual.loop_num_passes,
            ) != (24, 6, 18, depth):
                raise ValueError("Loaded depth or physical architecture is incorrect.")
            if model.model.language_model.config.loop_num_passes != depth:
                raise ValueError("Loaded text tower has the wrong pass count.")
            torch.cuda.synchronize()
            state["load_seconds"] = time.monotonic() - loaded_at
            state["configured_passes"] = actual.loop_num_passes
            state["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
            state["attention_implementation"] = actual._attn_implementation
            reference = report["depths"]["1"]
            if any(state[k] != reference[k] for k in ("parameter_dtypes", "attention_implementation")):
                raise ValueError("Model dtype or attention implementation changed across depths.")
            report["stage"] = f"verify prefill at {depth} passes"
            save_status(args.out, report)
            state["prefill"] = {}
            trace_prefill(model, torch, DynamicCache, next(iter(inputs.values()))[0], depth, state["prefill"])
            report["stage"] = f"collect at {depth} passes"
            save_status(args.out, report)

            # Every depth gets the same immutable CPU token IDs. Each generate starts with no past cache.
            started = time.monotonic()
            collect_depth(
                depth,
                inputs,
                args.out / filename,
                partial(generate_reply, model, tokenizer, torch, end_message=end_message, end_turn=end_turn, pad=pad),
            )
            state.update(collection_seconds=time.monotonic() - started, completed=len(inputs))
            state["output_sha256"] = hashlib.sha256((args.out / filename).read_bytes()).hexdigest()
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True, help="Load weights and collect all three depths.")
    parser.add_argument(
        "--allow-download", action="store_true", help="Fetch the pinned public snapshot when uncached."
    )
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New directory. Existing directories are rejected.")
    args = parser.parse_args()
    rows = load_inputs(args.inputs)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "in_progress",
        "stage": "check runtime",
        "model": MODEL,
        "revision": REVISION,
        "input_sha256": INPUT_SHA256,
        "seed": 0,
        "generation": "greedy",
        "use_cache": True,
        "max_new_tokens": CAP,
        "requested_dtype": "bfloat16",
        "python": platform.python_version(),
        "depth_order": [1, 2, 3],
        "depths": {},
    }
    started = time.monotonic()
    save_status(args.out, report)
    try:
        run(args, rows, report)
        report.update(status="complete", stage="all three depths collected")
    except BaseException as exc:
        # Exceptions from downloads can include temporary signed URLs; persist only an error category.
        report.update(status="stopped", error=type(exc).__name__)
        raise
    finally:
        report["total_seconds"] = time.monotonic() - started
        save_status(args.out, report)


if __name__ == "__main__":
    main()
