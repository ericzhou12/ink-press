"""Measure rounding on a fixed sample of public Inkling weights and a local adapter.

python -B -m competition.state_tracking.rounding_probe CHECKPOINT [--cross-check]
With --cross-check use disjoint blocks and verify native Torch rounding with fp32 as a control.
Reads 121 bounded public byte ranges. No weights are saved, uploaded or served.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from . import weight_edit as edit
from .evaluate import release_of_recipe

BASE = ("thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
SHARD = f"https://huggingface.co/{BASE[0]}/resolve/{BASE[1]}/model-00001-of-00001.safetensors"
LENGTH = 19_526_019_168
HEADER = 148_416
HEADER_SHA = "a154b6ce2ead7032e9c0edcdcf020bf819a35f5078a36cce90938abe4d2c5247"
NAMES = {"q_proj": "wq_du", "k_proj": "wk_dv", "v_proj": "wv_dv", "o_proj": "wo_ud", "relative_position_bias": "wr_du"}


def fetch(start, size):
    """The URL and requested bytes depend only on the public checkpoint."""
    if start < 0 or not 0 < size <= HEADER or start + size > LENGTH:
        raise ValueError("Unbounded range")
    span = f"{start}-{start + size - 1}"
    request = Request(SHARD, headers={"Range": f"bytes={span}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=20) as response:  # noqa: S310
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{LENGTH}":
            raise ValueError("Server did not honor the pinned range")
        data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Incomplete range")
        return data


def block(name, info, *, other=False):
    """Choose one of 128 equal contiguous row blocks per physical matrix, before reading its values."""
    rows, cols = info["shape"]
    left, right = info["data_offsets"]
    if info["dtype"] != "BF16" or rows % 128 or right - left != 2 * rows * cols:
        raise ValueError("Unexpected projection layout")
    which = hashlib.sha256(name.encode("ascii")).digest()[0] % 128
    if other:
        which ^= 64
    count = rows // 128
    first = which * count
    return first, count, HEADER + left + 2 * cols * first, 2 * cols * count


def measure(base, delta):
    """Model a single bf16 write of W + Δ with a float32 intermediate."""
    if base.shape != delta.shape or not np.isfinite(base).all() or not np.isfinite(delta).all():
        raise ValueError("Bad sample")
    actual = edit._decode(edit._encode(base + delta)) - base
    return metrics(actual, delta)


def metrics(actual, delta):
    return Counter(
        entries=delta.size,
        changed=int(np.count_nonzero(delta)),
        vanished=int(np.count_nonzero((delta != 0) & (actual == 0))),
        target_sq=float(np.sum(delta**2)),
        error_sq=float(np.sum((actual - delta) ** 2)),
        stored_sq=float(np.sum(actual**2)),
        inner=float(np.sum(delta * actual)),
    )


def describe(s):
    return {
        "entries": s["entries"],
        "nonzero_updates": s["changed"],
        "rounded_to_zero": s["vanished"],
        "zero_fraction": s["vanished"] / s["changed"],
        "relative_l2_error": math.sqrt(s["error_sq"] / s["target_sq"]),
        "cosine": s["inner"] / math.sqrt(s["target_sq"] * s["stored_sq"]),
        "parallel_coefficient": s["inner"] / s["target_sq"],
    }


def cross_check(raw, a, b, delta):
    """Decode BF16 natively, multiply separately in double precision and check each BF16 rounding decision."""
    import torch  # noqa: PLC0415

    def unpack(bits):
        return torch.frombuffer(bytearray(bits.tobytes()), dtype=torch.bfloat16).view(bits.shape).double()

    d = 2 * (unpack(b) @ unpack(a))
    w = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(d.shape).double()
    native = (w + d).float().bfloat16().double() - w
    expected = edit._decode(edit._encode(w.numpy() + delta)) - w.numpy()
    if not np.array_equal(native.numpy(), expected) or not np.allclose(d.numpy(), delta, atol=1e-15, rtol=1e-12):
        raise ValueError("Torch disagrees on the update or rounding")
    return metrics(((w + d).float().double() - w).numpy(), d.numpy())


def audit(folder, *, other=False):
    data = (folder / "adapter_model.safetensors").read_bytes()
    config = (folder / "adapter_config.json").read_bytes()
    if (hashlib.sha256(data).hexdigest(), hashlib.sha256(config).hexdigest()) != (edit.WEIGHTS, edit.CONFIG):
        raise ValueError("Unexpected adapter")
    cfg = json.loads(config)
    if release_of_recipe() != BASE or (cfg["base_model_name_or_path"], cfg["revision"]) != BASE:
        raise ValueError("Different base")
    header = fetch(0, HEADER)
    if hashlib.sha256(header).hexdigest() != HEADER_SHA:
        raise ValueError("Different base header")
    tensors = json.loads(header[8:])
    stats = defaultdict(Counter)
    digest = hashlib.sha256()
    counts = Counter()
    for layer, projection, a, b in edit._pairs(data):
        key = f"model.llm.layers.{layer}.attn.{NAMES[projection]}.weight"
        info = tensors[key]
        if info["shape"] != [b.shape[0], a.shape[1]]:
            raise ValueError("Incompatible shapes")
        first, count, offset, size = block(key, info, other=other)
        raw = fetch(offset, size)
        digest.update(raw)
        block_b = edit._decode(b[first : first + count])
        delta = (cfg["lora_alpha"] / cfg["r"]) * (block_b @ edit._decode(a))
        base = edit._decode(np.frombuffer(raw, dtype="<u2")).reshape(delta.shape)
        result = measure(base, delta)
        if other:
            stats["fp32_control"].update(cross_check(raw, a, b[first : first + count], delta))
        for group in ("all", projection, "before" if layer < 6 else "loop" if layer < 18 else "after"):
            stats[group].update(result)
        counts[projection] += 1
    if counts != dict.fromkeys(NAMES, 24):
        raise ValueError("Missing projections")
    return {
        "sample": "opposite" if other else "original",
        "base_revision": BASE[1],
        "shard_header_sha256": HEADER_SHA,
        "sample_sha256": digest.hexdigest(),
        "adapter_sha256": edit.WEIGHTS,
        "groups": {k: describe(v) for k, v in stats.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--cross-check", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.checkpoint, other=args.cross_check), indent=2, allow_nan=False) + "\n")
