"""Verify inference copies with small BF16 tensors arranged like the original 24-layer checkpoint."""

import hashlib
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from . import weight_edit as edit  # noqa: E402


@pytest.fixture
def source(tmp_path, monkeypatch):
    header = {"__metadata__": {"format": "pt"}}
    body = bytearray()
    for layer in range(24):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias"):
            for factor, shape in (("A", (16, 3)), ("B", (2, 16))):
                name = f"base_model.model.model.language_model.layers.{layer}.self_attn.{proj}.linear.lora_{factor}.weight"
                start = len(body)
                # All entries are integers exactly representable in BF16.
                values = (np.arange(np.prod(shape)) % 7 + layer + 1).astype("<f4")
                if factor == "B":
                    values[::3] *= -1
                body.extend((values.view("<u4") >> 16).astype("<u2").tobytes())
                header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, len(body)]}
    metadata = json.dumps(header).encode()
    metadata += b" " * (-len(metadata) % 8)
    raw = len(metadata).to_bytes(8, "little") + metadata + body
    root = tmp_path / "source"
    root.mkdir()
    config = b'{"r":16,"lora_alpha":32}'
    (root / "adapter_model.safetensors").write_bytes(raw)
    (root / "adapter_config.json").write_bytes(config)
    monkeypatch.setattr(edit, "WEIGHTS", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(edit, "CONFIG", hashlib.sha256(config).hexdigest())
    return root


def tensors(path: Path):
    raw = path.read_bytes()
    offset = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:offset])
    del header["__metadata__"]
    result = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        bits = np.frombuffer(raw[offset + start : offset + end], dtype="<u2")
        result[name] = (bits.astype("<u4") << 16).view("<f4").reshape(info["shape"]).astype(float)
    return result


@pytest.mark.parametrize(
    "arm,scale,count",
    [
        ("original", 1, 0),
        ("half", 0.5, 120),
        ("strong", 1.5, 120),
        ("late", 1.25, 6),
        ("matched", 1.0889080018633932, 120),
    ],
)
def test_realized_updates(source, tmp_path, arm, scale, count):
    before = {file.name: file.read_bytes() for file in source.iterdir()}
    out = tmp_path / arm
    report = edit.create_adapter(source, out, arm)
    assert report == edit.create_adapter(source, tmp_path / "repeat", arm)
    assert report["scale"] == pytest.approx(scale)
    assert report["changed_matrices"] == count
    assert before == {file.name: file.read_bytes() for file in source.iterdir()}
    assert sorted(p.name for p in out.iterdir()) == sorted(before)
    assert (out / "adapter_config.json").read_bytes() == before["adapter_config.json"]
    filename = "adapter_model.safetensors"
    assert hashlib.sha256((out / filename).read_bytes()).hexdigest() == report["weights_sha256"]
    old, new = tensors(source / filename), tensors(out / filename)
    distance, total = 0.0, 0.0
    for key, b in old.items():
        if key.endswith("lora_A.weight"):
            np.testing.assert_array_equal(new[key], b)
            continue
        targeted = any(f"layers.{n}.self_attn.o_proj." in key for n in range(18, 24))
        expected = scale if arm != "late" or targeted else 1
        if expected == 1:
            np.testing.assert_array_equal(new[key], b)
        else:
            np.testing.assert_allclose(new[key], expected * b, rtol=0.004)
        a = old[key.replace("lora_B", "lora_A")]
        distance += np.sum((2 * (new[key] - b) @ a) ** 2)
        total += np.sum((2 * b @ a) ** 2)
    assert report["relative_distance"] == pytest.approx(np.sqrt(distance / total))
    with pytest.raises(FileExistsError):
        edit.create_adapter(source, out, arm)


def test_ties_to_even():
    values = np.array([1 + 1 / 256, 1 + 3 / 256, -1 - 1 / 256, -1 - 3 / 256])
    assert edit._encode(values).tolist() == [0x3F80, 0x3F82, 0xBF80, 0xBF82]


@pytest.mark.parametrize("name", ["adapter_config.json", "adapter_model.safetensors"])
def test_reject_different_source(source, tmp_path, name):
    (source / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Wrong source"):
        edit.create_adapter(source, tmp_path / "out", "late")
    assert not (tmp_path / "out").exists()


def test_reject_nested_output_and_unknown_arms(source, tmp_path):
    with pytest.raises(ValueError, match="separate"):
        edit.create_adapter(source, source / "nested", "late")
    with pytest.raises(ValueError, match="Unknown"):
        edit.create_adapter(source, tmp_path / "out", "custom")
    assert not (source / "nested").exists()
    assert not (tmp_path / "out").exists()
