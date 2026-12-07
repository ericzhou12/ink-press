"""Check an answer-free transfer roster offline before registering its digest.

python -m competition.state_tracking.gym_transfer_preflight INPUTS.jsonl --sha256 PROJECTION_DIGEST

The key holder computes the digest of the projection independently. No private key file is used here.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

from .gym_tasks import TASKS
from .gym_transfer_worker import REQUEST_SHA, validate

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


def assignment(ids):
    """Audit only identifiers and their order. Never regenerate an evaluation example."""
    counts = dict.fromkeys(TASKS, 0)
    covered = None
    if ids != sorted(ids, key=lambda uid: hashlib.sha256(uid.encode()).digest()):
        raise ValueError("Expected SHA-256 order of item IDs")
    for position, uid in enumerate(ids, 1):
        match = re.fullmatch(r"dev-gym-([a-z_]+)-([a-f0-9]{6})-([0-9]{6})", uid)
        if not match:
            raise ValueError("Malformed development ID")
        task, tag, seed = match.groups()
        if task not in TASKS or not 201000 <= int(seed) <= 201011:
            raise ValueError("Unexpected task or seed band")
        expected_tag = hashlib.sha256(json.dumps(TASKS[task], sort_keys=True).encode()).hexdigest()[:6]
        if tag != expected_tag:
            raise ValueError("Task configuration changed")
        counts[task] += 1
        if covered is None and all(counts.values()):
            covered = position
    if len(counts) != 12 or set(counts.values()) != {10} or len(set(ids)) != len(ids):
        raise ValueError("Expected ten distinct items per registered task")
    return {"by_task": counts, "first_prefix_with_all_tasks": covered}


def registered(data):
    result = inspect(data, REQUEST_SHA)
    return result | assignment([json.loads(line)["item_id"] for line in data.splitlines()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="?", default=RESULTS / "gym-transfer-1/inputs.jsonl")
    parser.add_argument("--sha256", help="Check a proposed projection instead of the registered roster")
    args = parser.parse_args()
    data = args.inputs.read_bytes()
    report = inspect(data, args.sha256) if args.sha256 else registered(data)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
