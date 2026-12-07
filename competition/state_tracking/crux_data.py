"""Prepare the blinded CRUXEval-O pilot from Meta's MIT-licensed data (copyright 2023 Meta).

Only inputs.jsonl goes to the worker. Keep key.jsonl local for grading.
Run python -m competition.state_tracking.crux_data --source cruxeval.jsonl --out DIR [--run crux-o-2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "190faf16d175b5847b0af05d937872b1fb395942"
SOURCE_URL = f"https://raw.githubusercontent.com/facebookresearch/cruxeval/{REVISION}/data/cruxeval.jsonl"
SOURCE_SHA256 = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
RANK_WINDOWS = {"crux-o-1": slice(0, 32), "crux-o-2": slice(32, 96)}


def build_roster(rows: list[dict], *, run: str = "crux-o-1") -> tuple[list[dict], list[dict], list[dict]]:
    """Select by ID alone and return separate requests, answer keys and prompt commitments."""
    if len(rows) != 800 or {r["id"] for r in rows} != {f"sample_{i}" for i in range(800)}:
        raise ValueError("Expected each of the 800 CRUXEval IDs exactly once")
    if run not in RANK_WINDOWS:
        raise ValueError(f"Unknown CRUXEval run {run!r}")
    ranked = sorted(rows, key=lambda row: hashlib.sha256(("crux-o-1/" + row["id"]).encode()).digest())
    inputs, keys, selection = [], [], []
    for row in ranked[RANK_WINDOWS[run]]:
        item_id = row["id"]
        prompt = (
            "What does the following Python code print? Give only the return value of f as a Python literal. "
            "Quote strings, including any strings inside collections. Do not include an explanation or Markdown.\n\n"
            f"```python\n{row['code']}\n\nprint(repr(f({row['input']})))\n```"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        inputs.append({"item_id": item_id, "messages": messages})
        keys.append({"item_id": item_id, "expected": row["output"]})
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        selection.append({"item_id": item_id, "request_sha256": digest})
    return inputs, keys, selection


def prepare(source: Path, out: Path, *, run: str = "crux-o-1") -> None:
    """Verify source bytes before parsing and refuse to overwrite an existing roster."""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Wrong CRUXEval source checksum. Fetch the pinned file from {SOURCE_URL}")
    roster = build_roster([json.loads(line) for line in data.splitlines()], run=run)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / name for name in ("inputs.jsonl", "key.jsonl", "selection.jsonl")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Use a new directory for the CRUXEval roster")
    for path, records in zip(paths, roster, strict=True):
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", choices=tuple(RANK_WINDOWS), default="crux-o-1")
    args = parser.parse_args()
    prepare(args.source, args.out, run=args.run)


if __name__ == "__main__":
    main()
