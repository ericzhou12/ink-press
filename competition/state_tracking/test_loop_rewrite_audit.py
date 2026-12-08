"""Exercise the terminal archive checks with frozen public prompts and invented replies."""

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from . import loop_rewrite_audit as check

# Independent tokenization fixture for the common prompt through "Sequence:", then each space-prefixed atom.
PREFIX = (
    "200002 200004 34182 279 154554 150628 25 220 15 200010 200000 200004 391 2184 149876 150325 152090 "
    "151319 149923 153320 167034 13 149954 150154 153547 11 152379 149971 154552 198 113384 165082 157645 "
    "169247 13 167747 151319 149876 150757 153547 149882 192078 171775 165082 157645 13 198 32 2 196994 32 "
    "149880 149939 2 196994 33 150154 193581 13 149897 2 196994 33 154479 196994 33 149897 2 13 149939 2 "
    "196994 32 154479 196994 32 149939 2 13 198 72358 150130 149876 156897 165269 149881 150410 11 167291 "
    "149910 156465 13 68014 81617 25"
)
ATOM = {"A#": (149897, 2), "B#": (149939, 2), "#A": (196994, 32), "#B": (196994, 33)}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def panel():
    renders, tokens, depths, files = {}, {}, {}, {}
    for line in check.ROSTER.read_bytes().splitlines():
        item = json.loads(line)
        key, text = item["item_id"], item["messages"][0]["content"]
        rendered = (
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{text}<|end_message|><|message_model|><|content_text|>"
        )
        renders[key] = sha(rendered.encode())
        ids = list(map(int, PREFIX.split()))
        for atom in text.split("Sequence: ")[1].split():
            ids.extend(ATOM[atom])
        ids.extend([200010, 200001, 200004])
        tokens[key] = sha(struct.pack("<118q", *ids))
    for depth, filename in ((1, "one.jsonl"), (3, "three.jsonl"), (5, "five.jsonl")):
        n = depth * 12 + 12
        depths[str(depth)] = {
            "configured_passes": depth,
            "parameter_dtypes": ["torch.bfloat16"],
            "attention_implementation": "sdpa",
            "load_seconds": 1,
            "collection_seconds": 50,
            "completed": 48,
            "prefill": {
                "physical_layer_ids": [*range(6), *(6 + i % 12 for i in range(12 * depth)), *range(18, 24)],
                "cache_update_indices": [*range(18), *range(24, n), *range(18, 24)],
            },
        }
        files[filename] = [
            {
                "item_id": key,
                "passes": depth,
                "attempt": 1,
                "seed": 0,
                "prompt_ids_sha256": digest,
                "prompt_tokens_including_opener": 118,
                "error": None,
                "response": "A",
                "malformed": False,
                "finish_reason": "stop",
                "seconds": 1.0,
                "generated_ids": [32, 200010, 200006],
                "completion_tokens": 3,
            }
            for key, digest in tokens.items()
        ]
    report = check.SETTINGS | {
        "gpu": "NVIDIA H200",
        "total_seconds": 160,
        "rendered_prompt_sha256": renders,
        "prompt_ids_sha256": tokens,
        "depths": depths,
    }
    return report, files


def seal(folder, report, files):
    for depth, name in zip(("1", "3", "5"), files, strict=True):
        raw = "".join(json.dumps(row) + "\n" for row in files[name]).encode()
        (folder / name).write_bytes(raw)
        report["depths"][depth]["output_sha256"] = sha(raw)
    (folder / "run.json").write_text(json.dumps(report))
    manifest = "".join(f"{sha((folder / name).read_bytes())}  {name}\n" for name in (*files, "run.json"))
    (folder / "finished.sha256").write_text(manifest)


def test_cli_accepts_complete_panel_with_flagged_malformed_and_cutoff(tmp_path, panel):
    report, files = panel
    files["three.jsonl"][0].update(response=None, malformed=True, generated_ids=[32, 32, 200006])
    files["five.jsonl"][0].update(
        response="A" * 64, finish_reason="length", generated_ids=[32] * 64, completion_tokens=64
    )
    seal(tmp_path, report, files)
    output = subprocess.check_output(
        [sys.executable, "-BS", "-m", "competition.state_tracking.loop_rewrite_audit", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[2],
    )
    result = json.loads(output)
    assert result == check.audit(tmp_path)
    assert result["replies"] == 144 and result["status"] == "verified" and "response" not in result
    (tmp_path / "one.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="SHA-256"):
        check.audit(tmp_path)


@pytest.mark.parametrize("field", ["physical_layer_ids", "cache_update_indices"])
def test_route_order_not_only_length(tmp_path, panel, field):
    report, files = panel
    trace = report["depths"]["5"]["prefill"][field]
    trace[65], trace[64] = trace[64], trace[65]
    seal(tmp_path, report, files)
    with pytest.raises(ValueError, match=field):
        check.audit(tmp_path)


@pytest.mark.parametrize("field", ["rendered_prompt_sha256", "prompt_ids_sha256"])
def test_consistently_substituted_prompt_still_fails(tmp_path, panel, field):
    report, files = panel
    report[field][next(iter(report[field]))] = "f" * 64
    if field == "prompt_ids_sha256":
        for rows in files.values():
            rows[0][field] = "f" * 64
    seal(tmp_path, report, files)
    with pytest.raises(ValueError, match="manifest"):
        check.audit(tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"item_id": "duplicate"},
        {"completion_tokens": 2},
        {"attempt": True},
        {"passes": 3},
        {"seed": False},
        {"prompt_tokens_including_opener": 119},
        {"prompt_ids_sha256": "a" * 64},
        {"seconds": float("nan")},
        {"finish_reason": "length"},
        {"error": "TimeoutError"},
        {"generated_ids": [True, 200010, 200006]},
        {"generated_ids": [201024, 200010, 200006]},
        {"generated_ids": [200006, 200010, 200006]},
        {"generated_ids": [32, 32, 200006]},
        {"generated_ids": [32, 32, 32]},
        {"generated_ids": [200001, 200010, 200006]},
        {"malformed": True},
        {"response": None},
    ],
)
def test_bad_reply_even_with_recomputed_hashes(tmp_path, panel, changes):
    report, files = panel
    files["one.jsonl"][2].update(changes)
    seal(tmp_path, report, files)
    with pytest.raises(ValueError):
        check.audit(tmp_path)


@pytest.mark.parametrize("fault", ["partial", "order", "status", "sampling", "dtype", "missing"])
def test_resealed_incomplete_or_inconsistent_run(tmp_path, panel, fault):
    report, files = panel
    rows = files["three.jsonl"]
    if fault == "partial":
        rows.pop()
    elif fault == "order":
        rows.reverse()
    elif fault == "status":
        report["status"] = "in_progress"
    elif fault == "sampling":
        report["generation"] = "sample"
    elif fault == "dtype":
        report["depths"]["3"]["parameter_dtypes"] = ["torch.float32"]
    elif fault == "missing":
        report["depths"]["3"]["completed"] = 47
    seal(tmp_path, report, files)
    with pytest.raises(ValueError):
        check.audit(tmp_path)


@pytest.mark.parametrize("filename", ["run.json", "one.jsonl", "three.jsonl", "five.jsonl", "finished.sha256"])
def test_allowlisted_files_cannot_be_symlinks(tmp_path, panel, filename):
    seal(tmp_path, *panel)
    path = tmp_path / filename
    target = path.rename(tmp_path / "other-file")
    path.symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        check.audit(tmp_path)


def test_padded_head_ids_are_reported_separately(tmp_path, panel):
    report, files = panel
    files["five.jsonl"][0].update(generated_ids=[200058, 201023, 32, 200010, 200006], completion_tokens=5)
    seal(tmp_path, report, files)
    assert check.audit(tmp_path)["padded_token_ids"] == 2
