"""Verify CRUX-O-2 from a local copy of the pinned public dataset, without writing a key."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .crux_data import SOURCE_SHA256, SOURCE_URL, build_roster
from .crux_decision import ARMS, COMMITMENT, ROOT, checked, evaluate, read_replies
from .crux_score import CAP

# Raw evidence committed in 06e09d9c before the aggregate readout in 5ce79b14.
MANIFEST = "09838b6d85931591a1999a372954ee1dd1497fe0b0b47b56ceef5893a7e01c45"


def verify(source: Path) -> None:
    data = checked(source, SOURCE_SHA256)
    inputs, keys, selection = build_roster([json.loads(line) for line in data.splitlines()], run="crux-o-2")
    hashes = json.loads(checked(ROOT / "selection.json", COMMITMENT))["sha256"]
    for name, rows in (("inputs.jsonl", inputs), ("selection.jsonl", selection), ("key.jsonl", keys)):
        encoded = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode()
        if hashlib.sha256(encoded).hexdigest() != hashes[name]:
            raise ValueError(f"Source does not reproduce {name}")
        if name != "key.jsonl":
            checked(ROOT / name, hashes[name])

    manifest = ROOT / "manifest.json"
    metadata = json.loads(checked(manifest, MANIFEST))
    if metadata["inputs_sha256"] != hashes["inputs.jsonl"]:
        raise ValueError("Run and roster use different prompts")
    paths = {arm: f"{arm}/replies.jsonl" for arm in ARMS}
    replies = read_replies(manifest, paths)
    expected = [row["item_id"] for row in inputs]
    for name, rows in replies.items():
        arm = metadata["arms"][name]
        if [row["item_id"] for row in rows] != expected or len(rows) != arm["replies"]:
            raise ValueError("Unexpected reply coverage or order")
        if arm["status"] != "completed" or arm["failed_requests"] or any(r.get("error") for r in rows):
            raise ValueError("Expected two completed arms with no failed requests")
        cutoffs = [r for r in rows if r["finish_reason"] == "length"]
        if len(cutoffs) != arm["cut_off_at_the_limit"] or any(r["completion_tokens"] != CAP for r in cutoffs):
            raise ValueError("Cutoff count or length disagrees with the run")
    report = evaluate(keys, replies)
    report["raw_files"] = paths
    report["manifest_sha256"] = MANIFEST
    if (json.dumps(report, indent=2, allow_nan=False) + "\n").encode() != (ROOT / "readout.json").read_bytes():
        raise ValueError("Replayed CRUX-O-2 grades differ from the saved report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=f"Local copy of {SOURCE_URL}")
    verify(parser.parse_args().source)
    sys.stdout.write("Matched the CRUX-O-2 roster, key digest, two raw reply files and full report.\n")
