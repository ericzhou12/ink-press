"""Synthetic BF16 arithmetic, layout and range checks. No Hub or model calls."""

import hashlib
import io
import json

import pytest

np = pytest.importorskip("numpy")

from . import rounding_probe as probe  # noqa: E402


def test_exact_tie_even_and_nonzero_denominator():
    # BF16 neighbors above one are spaced by 1/128. A halfway step rounds to even.
    base = np.array([1.0, 1 + 1 / 128, 1.0, -1.0, 1.0])
    delta = np.array([1, 1, 2, -1, 0]) / 256
    expected = np.array([0, 2, 2, 0, 0]) / 256
    s = probe.describe(probe.measure(base, delta))
    assert (s["entries"], s["nonzero_updates"], s["rounded_to_zero"]) == (5, 4, 2)
    assert s["zero_fraction"] == 0.5
    assert s["relative_l2_error"] == pytest.approx(np.linalg.norm(expected - delta) / np.linalg.norm(delta))
    assert s["cosine"] == pytest.approx((delta @ expected) / np.linalg.norm(delta) / np.linalg.norm(expected))
    assert s["parallel_coefficient"] == pytest.approx((delta @ expected) / (delta @ delta))
    with pytest.raises(ValueError, match="Bad sample"):
        probe.measure(base, delta[:3])


@pytest.mark.parametrize("status,start,length", [(206, 10, 4), (200, 10, 4), (206, 11, 4), (206, 10, 3)])
def test_range_check(monkeypatch, status, start, length):
    def fake(request, *, timeout):
        assert request.full_url == probe.SHARD and request.get_header("Range") == "bytes=10-13"
        assert request.get_header("Authorization") is None and timeout > 0
        response = io.BytesIO(bytes(length))
        response.status = status
        response.headers = {"Content-Range": f"bytes {start}-13/{probe.LENGTH}"}
        return response

    monkeypatch.setattr(probe, "urlopen", fake)
    if (status, start, length) == (206, 10, 4):
        assert probe.fetch(10, 4) == bytes(4)
    else:
        with pytest.raises(ValueError):
            probe.fetch(10, 4)
    with pytest.raises(ValueError, match="Unbounded"):
        probe.fetch(0, probe.HEADER + 1)


def test_mock_snapshot(tmp_path, monkeypatch):
    cfg = {"base_model_name_or_path": probe.BASE[0], "revision": probe.BASE[1], "r": 16, "lora_alpha": 32}
    config = json.dumps(cfg).encode()
    (tmp_path / "adapter_config.json").write_bytes(config)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"mock")
    monkeypatch.setattr(probe.edit, "CONFIG", hashlib.sha256(config).hexdigest())
    monkeypatch.setattr(probe.edit, "WEIGHTS", hashlib.sha256(b"mock").hexdigest())
    pairs = []
    header = {}
    payload = bytearray()
    for layer in range(24):
        for projection, target in probe.NAMES.items():
            key = f"model.llm.layers.{layer}.attn.{target}.weight"
            offset = len(payload)
            payload.extend(probe.edit._encode(np.ones((256, 3))).tobytes())
            header[key] = {"shape": [256, 3], "dtype": "BF16", "data_offsets": [offset, len(payload)]}
            a, b = np.ones((16, 3)) / 32, np.ones((256, 16)) / 32
            pairs.append((layer, projection, probe.edit._encode(a), probe.edit._encode(b)))
    monkeypatch.setattr(probe.edit, "_pairs", lambda data: iter(pairs))
    blob = json.dumps(header).encode()
    prefix = len(blob).to_bytes(8, "little") + blob
    monkeypatch.setattr(probe, "HEADER", len(prefix))
    monkeypatch.setattr(probe, "HEADER_SHA", hashlib.sha256(prefix).hexdigest())
    source = prefix + payload
    reads = []

    def fetch(start, length):
        reads.append((start, length))
        return source[start : start + length]

    monkeypatch.setattr(probe, "fetch", fetch)
    report = probe.audit(tmp_path)
    assert len(reads) == len(set(reads)) == 121
    assert sum(length for _, length in reads[1:]) == len(payload) // 128
    assert report["groups"]["all"]["entries"] == 720
    assert report["groups"]["loop"]["entries"] == 360
    assert report["groups"]["all"]["cosine"] == 1
    assert report["groups"]["all"]["relative_l2_error"] == 0
    monkeypatch.setattr(probe, "HEADER_SHA", "wrong")
    with pytest.raises(ValueError, match="header"):
        probe.audit(tmp_path)
    (tmp_path / "adapter_config.json").write_bytes(b"other")
    with pytest.raises(ValueError, match="adapter"):
        probe.audit(tmp_path)


def test_equal_disjoint_blocks():
    for rows, cols in [(3072, 2304), (1024, 2304), (2304, 3072), (384, 2304)]:
        info = {"shape": [rows, cols], "dtype": "BF16", "data_offsets": [100, 100 + 2 * rows * cols]}
        a, n, start, size = probe.block("key", info)
        b, m, next_start, other_size = probe.block("key", info, other=True)
        assert n == m == rows // 128 and abs(a - b) == rows // 2
        assert abs(start - next_start) == rows * cols and size == other_size == 2 * cols * n
        assert start == probe.HEADER + 100 + 2 * cols * a and max(a, b) + n <= rows
        assert max(size, other_size) <= probe.HEADER


def test_native_bf16_check_and_control():
    pytest.importorskip("torch")
    a = probe.edit._encode(np.ones((16, 3)) / 256)
    b = probe.edit._encode(np.ones((2, 16)) / 256)
    data = probe.edit._encode(np.ones((2, 3))).tobytes()
    delta = 2 * (probe.edit._decode(b) @ probe.edit._decode(a))
    assert probe.measure(np.ones_like(delta), delta)["vanished"] == 6
    control = probe.cross_check(data, a, b, delta)
    assert control["vanished"] == 0 and control["error_sq"] == 0
    with pytest.raises(ValueError, match="Torch disagrees"):
        probe.cross_check(data, a, b, delta * 2)


def test_saved_samples_reconcile():
    folder = probe.Path(__file__).parent / "results/adapter-geometry"
    records = [json.loads((folder / name).read_bytes()) for name in ["rounding.json", "rounding-check.json"]]
    assert records[0]["sample_sha256"] != records[1]["sample_sha256"]
    for record, missing in zip(records, (2849164, 2823543), strict=True):
        assert record["adapter_sha256"] == probe.edit.WEIGHTS
        assert record["base_revision"] == probe.BASE[1]
        assert record["shard_header_sha256"] == probe.HEADER_SHA
        groups = record["groups"]
        all_rows = groups["all"]
        assert all_rows["rounded_to_zero"] == missing
        for split in [probe.NAMES, ("before", "loop", "after")]:
            for field in ("entries", "nonzero_updates", "rounded_to_zero"):
                assert sum(groups[key][field] for key in split) == all_rows[field]
        for stats in groups.values():
            assert stats["zero_fraction"] == pytest.approx(stats["rounded_to_zero"] / stats["nonzero_updates"])
            c = stats["parallel_coefficient"]
            assert stats["relative_l2_error"] ** 2 == pytest.approx(1 - 2 * c + (c / stats["cosine"]) ** 2)
    assert records[1]["groups"]["fp32_control"]["rounded_to_zero"] == 105
