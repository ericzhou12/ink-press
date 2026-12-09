"""Seal an ungraded panel locally. Default output is a digest-only JSON receipt.

python -BS -m competition.state_tracking.panel_receipt PANEL ARCHIVE SOURCE_REVISION [--grader NEW_DIRECTORY]
The optional directory holds untrusted final answers for independent review. It never contains
prompts, model reasoning, parser error strings or tools. No network, grader or key is used.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from . import panel_worker as worker

PANELS = {p.label: p for p in (worker.IFEVAL, worker.XRD, worker.TWO_SOURCES)}
FIELDS = ("item_id", "seed", "response", "finish_reason", "completion_tokens", "prompt_tokens", "error")


def inventory(root):
    """Use only fixed local filenames. Reject links and extra files even if the receipt omits them."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid archive root")
    files = (*worker.FILES, "finished.sha256")
    if {p.name for p in root.iterdir()} != {path.split("/")[0] for path in files}:
        raise ValueError("Unexpected panel inventory")
    for arm in worker.ARMS:
        folder = root / arm
        if folder.is_symlink() or not folder.is_dir() or {p.name for p in folder.iterdir()} != {"replies.jsonl"}:
            raise ValueError("Unexpected arm inventory")
    if any((root / name).is_symlink() or not (root / name).is_file() for name in files):
        raise ValueError("Unexpected archive file type")
    return {name: worker.sha256(root / name) for name in files}


def project(path):
    """Restrict output to the fields needed by the blinded grader. Preserve malformed status."""
    lines = []
    times = []
    for line in path.read_bytes().splitlines():
        row = json.loads(line, object_pairs_hook=worker.gym.unique_object)
        if row.get("tool_calls"):
            raise ValueError("Unexpected tool output requires review")
        if row.get("malformed") is not None and not isinstance(row["malformed"], str):
            raise ValueError("Unexpected parser status")
        keep = {name: row[name] for name in FIELDS}
        keep["malformed"] = bool(row.get("malformed"))
        lines.append(json.dumps(keep, sort_keys=True, allow_nan=False) + "\n")
        times.append(row["seconds"])
    return "".join(lines).encode(), math.fsum(times)


def seal(panel, root, revision, grader=None):
    raw = inventory(root)
    result = worker.audit(panel, root, revision)
    projected = {}
    seconds = []
    for i, arm in enumerate(worker.ARMS):
        data, elapsed = project(root / arm / "replies.jsonl")
        if panel.arm_seconds and elapsed > panel.arm_seconds[i]:
            raise ValueError("Request times exceed arm allowance")
        seconds.append(elapsed)
        projected[arm + ".jsonl"] = data
    if math.fsum(seconds) > result["elapsed_seconds"]:
        raise ValueError("Sequential request times exceed worker duration")
    if raw != inventory(root):
        raise ValueError("Archive changed during verification")
    result.update(
        panel=panel.label,
        raw_sha256=raw,
        grader_sha256={name: hashlib.sha256(data).hexdigest() for name, data in projected.items()},
    )
    if grader is not None:
        target = grader.resolve()
        if target.is_relative_to(Path(__file__).resolve().parents[2]) or target.is_relative_to(root.resolve()):
            raise ValueError("Use a new directory outside the checkout and archive")
        target.mkdir(mode=0o700, parents=True, exist_ok=False)
        for name, blob in projected.items():
            with (target / name).open("xb") as stream:
                stream.write(blob)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS)
    parser.add_argument("archive", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--grader", type=Path)
    args = parser.parse_args()
    record = seal(PANELS[args.panel], args.archive, args.revision, args.grader)
    sys.stdout.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n")
