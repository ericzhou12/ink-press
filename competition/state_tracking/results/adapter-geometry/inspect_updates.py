"""Compare the two frozen attention adapters on CPU. No model execution or weight output."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = json.loads((HERE.parent / "heldout-1/manifest.json").read_text())["arms"]
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias")


def read(path, arm):
    """Read only the exact two published-in-manifest BF16 files, checked before parsing."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARMS[arm]["weights_sha256"]:
        raise ValueError(f"Unexpected weights for {arm}")
    offset = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:offset])
    header.pop("__metadata__", None)
    pairs = {(i, p): {} for i in range(24) for p in PROJECTIONS}
    for name, info in header.items():
        match = re.search(r"layers\.(\d+)\.self_attn\.(\w+)\.linear\.lora_([AB])\.weight$", name)
        if not match or info["dtype"] != "BF16":
            raise ValueError(name)
        layer, proj, factor = match.groups()
        start, end = info["data_offsets"]
        bits = np.frombuffer(data[offset + start : offset + end], dtype="<u2").astype("<u4")
        pairs[int(layer), proj][factor] = (bits << 16).view("<f4").reshape(info["shape"]).astype(float)
    return pairs


def inner(x, y):
    """Frobenius product of effective updates (32/16) BA, using only rank-by-rank products."""
    return float(4 * np.sum((x["B"].T @ y["B"]) * (x["A"] @ y["A"].T)))


def summarize(rl, sft):
    stats = {k: (inner(x, x), inner(sft[k], sft[k]), inner(x, sft[k])) for k, x in rl.items()}
    total = sum(v[0] for v in stats.values())
    result = {}
    for group, lo, hi in (("all", 0, 24), ("before", 0, 6), ("loop", 6, 18), ("after", 18, 24)):
        result[group] = {}
        for projection in ("all", *PROJECTIONS):
            rows = [v for (i, p), v in stats.items() if lo <= i < hi and projection in ("all", p)]
            xx, yy, xy = map(sum, zip(*rows, strict=True))
            result[group][projection] = {
                "count": len(rows),
                "negative": sum(c < 0 for _, _, c in rows),
                "cosine": xy / math.sqrt(xx * yy),
                "grpo_squared_norm_share": xx / total,
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grpo", type=Path)
    parser.add_argument("sft", type=Path)
    args = parser.parse_args()
    report = summarize(read(args.grpo, "e-grpo-1"), read(args.sft, "e-sft-2"))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
