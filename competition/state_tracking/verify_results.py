"""Rebuild the core inventory evidence offline. No model calls or third-party packages."""

import hashlib
import json
import os
import subprocess
import sys
from itertools import combinations

from .generator import generate
from .rank_direction import prepare
from .readout import load
from .weight_roster import RESULTS, program_key

ROOT = RESULTS.parents[2]
RANK_SOURCE = "571ae517d81e7e6bf70cd7079192422e4c97d5ec"


def check_splits(splits):
    """Discard counts, amounts and bin names, retaining which bins each operation uses."""
    shapes = {
        name: {tuple((kind, bins) for kind, bins, _ in program_key(item)[2]) for item in rows}
        for name, rows in splits.items()
    }
    for first, second in combinations(shapes, 2):
        if shapes[first] & shapes[second]:
            raise ValueError(f"Matching operation sequence and bin assignments across {first} and {second}")


def training_checks():
    splits = {}
    for split, count, file in (
        ("train", 50, "pool-st-1/train_items.jsonl"),
        ("dev", 10, "dev-eval-1/release/items.jsonl"),
        ("heldout", 10, "heldout-1/release/items.jsonl"),
    ):
        splits[split] = load(RESULTS / file)
        if generate(split, count, 0) != splits[split]:
            raise ValueError(f"Cannot reproduce {split} roster")
    check_splits(splits)
    _, actual = prepare()
    saved = json.loads((RESULTS / "rank-direction-1/audit.json").read_bytes())
    for key in ("sha256", "recipe_sha256", "training_seed"):
        if actual[key] != saved[key]:
            raise ValueError(f"Changed reward inputs or recipe at {key}")


def verify_length_files(raw):
    lines = (raw / "finished.sha256").read_text().splitlines()
    for line, name in zip(lines, ("release.jsonl", "adapter.jsonl"), strict=True):
        if line != f"{hashlib.sha256((raw / name).read_bytes()).hexdigest()}  {name}":
            raise ValueError(f"Long-list reply checksum mismatch for {name}")


def replay(target, *args):
    """Call only the fixed local scorers below and compare their complete output."""
    actual = subprocess.check_output(
        [sys.executable, "-B", "-S", *args], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}
    )
    if actual != (RESULTS / target).read_bytes():
        raise ValueError(f"Scorer output differs from {target}")
    sys.stdout.write(f"Matched {target}\n")


def main():
    training_checks()
    sys.stdout.write("Matched three rosters, the GRPO rows, reward assignments and training recipe.\n")
    replay("paired-dev-1/audit.json", "-m", "competition.state_tracking.paired_readout", RESULTS / "paired-dev-1")
    replay("heldout-1/readout.json", RESULTS / "heldout-1/regrade.py")
    replay(
        "rank-direction-1/readout.json",
        "-m",
        "competition.state_tracking.rank_readout",
        RESULTS / "rank-direction-1/raw",
        "--revision",
        RANK_SOURCE,
    )
    replay("dev-budget-frontier/summary.json", "-m", "competition.state_tracking.budget_frontier")
    replay("written-updates/readout.json", "-m", "competition.state_tracking.written_updates")
    raw = RESULTS / "mit-length-1/raw"
    verify_length_files(raw)
    replay(
        "mit-length-1/readout.json",
        "-m",
        "competition.state_tracking.mit_length",
        raw / "release.jsonl",
        raw / "adapter.jsonl",
    )
    replay("mit-rehearse-1/readout.json", RESULTS / "mit-rehearse-1/verify.py")


if __name__ == "__main__":
    main()
