"""Validate one sealed LOOP-REWRITE-1 collection with the standard library, without grading replies."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from competition.role_conflict import varloop_collect as native

from . import loop_rewrite_worker as worker

ROSTER = Path(__file__).parent / "results" / "loop-rewrite-1" / "inputs.jsonl"
# Independent preflight with the pinned tokenizer, including the two-token direct opener.
# Each line is the item ID, little-endian int64 token SHA-256 and length, separated by one space.
TOKEN_MANIFEST = "7e323d9f133127f3f8a64bf83d194c1be204acd07263a517330e4413ca6cfbf9"
PROMPT_LENGTH = 118
# The projection has 201024 columns. The pinned tokenizer defines only the first 200058.
# Surface any ID in the padded region separately, without classifying it as a special marker.
HEAD_SIZE = 201024
TOKENIZER_SIZE = 200058
FIRST_SPECIAL = 199998
SETTINGS = {
    "study": "LOOP-REWRITE-1",
    "status": "complete",
    "stage": "all three depths collected",
    "input_sha256": worker.INPUT_SHA256,
    "rendered_with_opener_manifest_sha256": worker.RENDER_SHA256,
    "model": native.MODEL,
    "revision": native.REVISION,
    "weights_sha256": native.WEIGHTS_SHA256,
    "tokenizer_sha256": native.TOKENIZER_SHA256,
    "config_sha256": native.CONFIG_SHA256,
    "generation": "greedy",
    "seed": 0,
    "reasoning_effort": "none",
    "max_new_tokens": 64,
    "use_cache": True,
    "requested_dtype": "bfloat16",
    "depth_order": [1, 3, 5],
    "prompt_hash_encoding": "little-endian int64",
    "opener_ids": [200001, 200004],
    "stop_id": 200006,
    "end_message_id": 200010,
    "pad_id": 199999,
}


def _fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return obj


def _require(obj, expected, context):
    # JSON numbers, floats and booleans must remain distinct, including in the observed traces.
    for key, value in expected.items():
        if key not in obj or json.dumps(obj[key]) != json.dumps(value):
            raise ValueError(f"{context}: inconsistent {key}")


def _duration(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive duration.")


def _read_archive(folder):
    names = [*worker.DEPTHS.values(), "run.json"]
    for name in (*names, "finished.sha256"):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular, non-symlink file for {name}.")
    raw = {name: (folder / name).read_bytes() for name in names}
    expected = "".join(f"{hashlib.sha256(raw[name]).hexdigest()}  {name}\n" for name in names)
    if (folder / "finished.sha256").read_bytes() != expected.encode():
        raise ValueError("The terminal SHA-256 manifest is incomplete or disagrees with the archive.")
    return raw


def _verify_prompts(report, roster):
    renders, tokens = report["rendered_prompt_sha256"], report["prompt_ids_sha256"]
    if set(renders) != set(roster) or set(tokens) != set(roster):
        raise ValueError("Prompt roster mismatch.")
    for hashes, suffix, digest in ((renders, "", worker.RENDER_SHA256), (tokens, f" {PROMPT_LENGTH}", TOKEN_MANIFEST)):
        manifest = "".join(f"{key} {hashes[key]}{suffix}\n" for key in roster)
        if hashlib.sha256(manifest.encode()).hexdigest() != digest:
            raise ValueError("Frozen render or prompt token manifest mismatch.")


def _verify_reply(row, item_id, depth, prompt_hash):
    _require(
        row,
        {
            "item_id": item_id,
            "seed": 0,
            "attempt": 1,
            "passes": depth,
            "prompt_ids_sha256": prompt_hash,
            "prompt_tokens_including_opener": PROMPT_LENGTH,
            "error": None,
        },
        f"Depth {depth} reply",
    )
    _duration(row["seconds"])
    ids = row["generated_ids"]
    if (
        not isinstance(ids, list)
        or not 1 <= len(ids) <= 64
        or any(type(i) is not int or not 0 <= i < HEAD_SIZE for i in ids)
    ):
        raise ValueError("Invalid generated IDs.")
    stopped = ids[-1] == SETTINGS["stop_id"]
    if SETTINGS["stop_id"] in ids[:-1] or (not stopped and len(ids) != 64):
        raise ValueError("Invalid early stop or cutoff.")
    _require(row, {"completion_tokens": len(ids), "finish_reason": "stop" if stopped else "length"}, "Generation")
    malformed, response = row["malformed"], row["response"]
    if type(malformed) is not bool or (malformed and response is not None):
        raise ValueError("Malformed response metadata mismatch.")
    if not malformed:
        if stopped and ids[-2:] != [SETTINGS["end_message_id"], SETTINGS["stop_id"]]:
            raise ValueError("Missing native end-message marker.")
        if not isinstance(response, str) or "<|" in response or "|>" in response:
            raise ValueError("Invalid direct text response.")
        if any(FIRST_SPECIAL <= i < TOKENIZER_SIZE for i in (ids[:-2] if stopped else ids)):
            raise ValueError("Unflagged special token in direct text.")


def audit(folder: Path):
    raw = _read_archive(folder)
    report = json.loads(raw["run.json"], object_pairs_hook=_fields)
    _require(report, SETTINGS, "Run")
    if "error" in report or "H200" not in report["gpu"] or set(report["depths"]) != {"1", "3", "5"}:
        raise ValueError("Incomplete or unexpected device or depth record.")
    _duration(report["total_seconds"])
    roster = [item["item_id"] for item in worker.load_inputs(ROSTER)]
    _verify_prompts(report, roster)
    baseline = report["depths"]["1"]
    if not baseline["parameter_dtypes"] or not baseline["attention_implementation"]:
        raise ValueError("Missing kernel or dtype metadata.")
    padded_ids = 0
    for depth, filename in worker.DEPTHS.items():
        state = report["depths"][str(depth)]
        _require(
            state,
            {
                "configured_passes": depth,
                "completed": len(roster),
                "output_sha256": hashlib.sha256(raw[filename]).hexdigest(),
                "parameter_dtypes": baseline["parameter_dtypes"],
                "attention_implementation": baseline["attention_implementation"],
            },
            filename,
        )
        _duration(state["load_seconds"])
        _duration(state["collection_seconds"])
        _require(
            state["prefill"],
            {
                "physical_layer_ids": worker.expected_route(depth),
                "cache_update_indices": [*range(18), *range(24, 24 + 12 * (depth - 1)), *range(18, 24)],
            },
            f"Depth {depth} prefill",
        )
        rows = raw[filename].splitlines()
        if len(rows) != len(roster):
            raise ValueError(f"Wrong number of replies in {filename}.")
        for item_id, line in zip(roster, rows, strict=True):
            row = json.loads(line, object_pairs_hook=_fields)
            _verify_reply(row, item_id, depth, report["prompt_ids_sha256"][item_id])
            padded_ids += sum(i >= TOKENIZER_SIZE for i in row["generated_ids"])
    return {
        "study": report["study"],
        "status": "verified",
        "depths": report["depth_order"],
        "items_per_depth": len(roster),
        "replies": len(roster) * len(worker.DEPTHS),
        "padded_token_ids": padded_ids,
        "run_sha256": hashlib.sha256(raw["run.json"]).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    sys.stdout.write(json.dumps(audit(parser.parse_args().folder), indent=2) + "\n")
