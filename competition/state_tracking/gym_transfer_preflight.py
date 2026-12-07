"""Check an answer-free transfer roster offline before registering its digest.

python -m competition.state_tracking.gym_transfer_preflight INPUTS.jsonl --sha256 PROJECTION_DIGEST

The key holder computes the digest of the projection independently. No private key file is used here.
"""

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

from .gym_transfer_modal import validate

RESULTS = Path(__file__).parent / "results"
SOURCES = (
    ("gym-probe-1", "items.jsonl"),
    ("gym-probe-2", "items.jsonl"),
    ("pool-st-1", "train_items.jsonl"),
)
SUFFIX = "\n\nReply with only the final answer."


def fingerprints(content):
    """Keep case and punctuation. Report whitespace variants conservatively for review."""
    question = content.removesuffix(SUFFIX)
    normalized = " ".join(unicodedata.normalize("NFC", question).split())
    if not normalized:
        raise ValueError("Blank question")
    return hashlib.sha256(question.encode()).hexdigest(), hashlib.sha256(normalized.encode()).hexdigest()


def reference_fingerprints(name, filename):
    folder = RESULTS / name
    manifest = json.loads((folder / "manifest.json").read_text())
    expected = manifest["files"][filename]["sha256"] if name == "pool-st-1" else manifest["sha256"][filename]
    data = (folder / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Reference file changed in {name}")
    raw, normalized = set(), set()
    for line in data.splitlines():
        row = json.loads(line)
        a, b = fingerprints(row["messages"][1]["content"])
        if name.startswith("gym-") and row["source"]["question_sha256"] != a:
            raise ValueError(f"Stored question digest disagrees with the prompt in {name}")
        raw.add(a)
        normalized.add(b)
    return expected, raw, normalized


def inspect(data, expected):
    ids = validate(data, expected)
    questions = [fingerprints(json.loads(line)["messages"][1]["content"]) for line in data.splitlines()]
    if len({b for _, b in questions}) != len(ids):
        raise ValueError("Two questions match after normalizing whitespace or Unicode")
    sources = {}
    for name, filename in SOURCES:
        digest, raw, normalized = reference_fingerprints(name, filename)
        matches = [uid for uid, (_, b) in zip(ids, questions, strict=True) if b in normalized]
        if matches:
            exact = sum(a in raw for a, _ in questions)
            raise ValueError(f"{name} overlap, {exact} exact, {len(matches)} normalized, IDs {matches!r}")
        sources[name] = {"sha256": digest, "distinct_questions": len(raw), "normalized_matches": 0}
    return {"blind_sha256": expected, "count": len(ids), "references": sources}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(inspect(args.inputs.read_bytes(), args.sha256), indent=2) + "\n")
