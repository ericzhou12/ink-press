"""Create one reproducible inference adapter from the pinned E-GRPO-1 checkpoint.

python -m competition.state_tracking.weight_edit SOURCE_DIR NEW_DIR {original,half,strong,late,matched}
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

WEIGHTS = "452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee"
CONFIG = "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias")
ARMS = ("original", "half", "strong", "late", "matched")
# Squared norm share from results/adapter-geometry. Match the distance before BF16 rounding.
MATCHED = 1 + 0.25 * math.sqrt(0.12647412472545824)


def _pairs(data):
    offset = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:offset])
    header.pop("__metadata__", None)
    if len(header) != 240:
        raise ValueError("Expected 120 LoRA pairs")
    for layer in range(24):
        for projection in PROJECTIONS:
            stem = f"base_model.model.model.language_model.layers.{layer}.self_attn.{projection}.linear"
            pair = []
            for factor in ("A", "B"):
                info = header[f"{stem}.lora_{factor}.weight"]
                start, end = info["data_offsets"]
                if info["dtype"] != "BF16" or end - start != 2 * math.prod(info["shape"]):
                    raise ValueError(f"Invalid BF16 tensor at {stem}")
                bits = np.frombuffer(data, dtype="<u2", count=(end - start) // 2, offset=offset + start)
                pair.append(bits.reshape(info["shape"]))
            a, b = pair
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != 16 or b.shape[1] != 16:
                raise ValueError(f"Unexpected rank at {stem}")
            yield layer, projection, a, b


def _decode(bits):
    return (bits.astype("<u4") << 16).view("<f4").astype(np.float64)


def _encode(values):
    # Round FP32 to BF16, ties to even. Only the pinned finite factors enter this conversion.
    bits = values.astype("<f4").view("<u4")
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def _norm2(b, gram_a):
    """Squared Frobenius norm of the effective update 2 B A using the rank-16 Gram matrices."""
    return float(4 * np.sum((b.T @ b) * gram_a))


def _transform(raw: bytes, arm: str) -> tuple[bytes, dict]:
    if hashlib.sha256(raw).hexdigest() != WEIGHTS:
        raise ValueError("Wrong source weights")
    if arm not in ARMS:
        raise ValueError("Unknown edit")
    scale = {"original": 1.0, "half": 0.5, "strong": 1.5, "late": 1.25, "matched": MATCHED}[arm]
    output = bytearray(raw)
    changed = 0
    total = distance = rounding = 0.0
    for layer, projection, a_bits, b_bits in _pairs(output):
        a, b = _decode(a_bits), _decode(b_bits)
        gram = a @ a.T
        original = _norm2(b, gram)
        if not math.isfinite(original) or original <= 0:
            raise ValueError("Invalid source update")
        total += original
        if arm == "original" or (arm == "late" and (layer < 18 or projection != "o_proj")):
            continue
        # Scaling B alone scales the effective update once. A, metadata and other bytes stay intact.
        b_bits[:] = _encode(scale * b)
        edited = _decode(b_bits)
        delta = _norm2(edited - b, gram)
        error = _norm2(edited - scale * b, gram)
        if not (0 < delta < math.inf and 0 <= error <= (0.005 * scale) ** 2 * original):
            raise ValueError(f"Effective update failed precision check at {layer} {projection}")
        changed += 1
        distance += delta
        rounding += error
    if changed != {"original": 0, "late": 6}.get(arm, 120):
        raise ValueError("Unexpected number of changes")
    return bytes(output), {
        "arm": arm,
        "scale": scale,
        "changed_matrices": changed,
        "source_weights_sha256": WEIGHTS,
        "config_sha256": CONFIG,
        "weights_sha256": hashlib.sha256(output).hexdigest(),
        "relative_distance": math.sqrt(distance / total),
        "relative_rounding_error": math.sqrt(rounding / total),
    }


def create_adapter(source: Path, out: Path, arm: str) -> dict:
    """Write only the two inference files to a fresh directory and return verified hashes and distances."""
    if out.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be separate from source")
    config = (source / "adapter_config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != CONFIG:
        raise ValueError("Wrong source configuration")
    weights, report = _transform((source / "adapter_model.safetensors").read_bytes(), arm)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in (("adapter_model.safetensors", weights), ("adapter_config.json", config)):
        path = out / name
        with path.open("xb") as target:
            target.write(data)
        if path.read_bytes() != data:
            raise OSError(f"Write verification failed for {name}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(create_adapter(args.source, args.out, args.arm), indent=2, allow_nan=False) + "\n")
