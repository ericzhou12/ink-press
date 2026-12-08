"""Rebuild the core inventory evidence offline. No model calls or third-party packages."""

import hashlib
import json
import os
import subprocess
import sys
from itertools import combinations
from statistics import mean

from .budgets import by_budget, paired_credit_difference
from .generator import generate
from .paired_readout import index_rows, verify_files
from .prompt_baseline import with_draft_instruction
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


def verify_prompt_control():
    """The hosted prompt probe predates the local roster, even though both use the same item IDs."""
    folder = RESULTS / "probe-st-2"
    files = json.loads((folder / "manifest.json").read_bytes())["files"]
    names = ["spread_items.jsonl", "spread_items_drafted.jsonl", "spread.jsonl", "drafted.jsonl"]
    verify_files(folder, {name: files[name]["sha256"] for name in names}, names)
    items = load(folder / "spread_items.jsonl")
    if with_draft_instruction(items) != load(folder / "spread_items_drafted.jsonl"):
        raise ValueError("Hosted prompts differ beyond the draft instruction")
    plain = [r for r in load(folder / "spread.jsonl") if r["seed"] == 0]
    drafted = load(folder / "drafted.jsonl")
    pair = paired_credit_difference(items, plain, drafted, [0])
    arms = {"plain_seed_0": plain, "drafted": drafted}
    actual = {
        **{name: by_budget(items, rows) for name, rows in arms.items()},
        "drafted_less_plain": pair,
        "mean_generated_tokens": {name: mean(r["completion_tokens"] for r in rows) for name, rows in arms.items()},
        "prompt_tokens_added": mean(r["prompt_tokens"] for r in drafted) - mean(r["prompt_tokens"] for r in plain),
    }
    saved = json.loads((folder / "readout.json").read_bytes())["request_1"]["prompt_baseline"]
    # JSON serializes the numeric budget keys as strings.
    if pair["both_graded"] != 60 or json.loads(json.dumps(actual)) != saved:
        raise ValueError("Hosted prompt comparison differs from the archive")


def verify_effort_control():
    """Match each local effort setting to the same 60 prompts before comparing scores."""
    dev = RESULTS / "dev-eval-1"
    screen = RESULTS / "effort-screen-2"
    manifest = json.loads((dev / "manifest.json").read_bytes())
    hashes = manifest["sha256"] | manifest["effort_screen"]["sha256"]
    other = json.loads((screen / "manifest.json").read_bytes())["sha256"]
    saved = json.loads((screen / "readout.json").read_bytes())
    items = load(dev / "release/items.jsonl")
    arms = {}
    for root, folder, model, effort in (
        (dev, "release", "release", "minimal"),
        (dev, "release-e005", "release", 0.05),
        (screen, "release-e002", "release", 0.02),
        (dev, "e-grpo-1", "e-grpo-1", "minimal"),
    ):
        name = f"{model} at {effort}"
        run = root / folder
        names = [f"{folder}/{f}" for f in ("items.jsonl", "replies.jsonl", "report.json")]
        verify_files(root, hashes if root == dev else other, names)
        report = json.loads((run / "report.json").read_bytes())
        if (
            load(run / "items.jsonl") != items
            or report["extra_body"] != {"reasoning_effort": effort}
            or report["seeds"] != [0]
            or report["max_tokens"] != 768
            or report["temperature"] != 0.7
            or bool(report["adapter"]) != (model == "e-grpo-1")
        ):
            raise ValueError(f"Unexpected roster or effort for {name}")
        rows = load(run / "replies.jsonl")
        index_rows(items, rows, seeds=[0])
        arms[name] = rows
        scores = by_budget(items, rows)
        scores["mean_generated_tokens"] = mean(r["completion_tokens"] for r in rows)
        fields = ("graded", "right", "cut_off", "mean_credit", "mean_credit_interval", "mean_generated_tokens")
        if any(scores[k] != saved["runs"][name][k] for k in fields):
            raise ValueError(f"Effort scores differ for {name}")
    for second, first in (
        ("release at 0.02", "release at minimal"),
        ("release at 0.02", "release at 0.05"),
        ("e-grpo-1 at minimal", "release at 0.02"),
    ):
        pair = paired_credit_difference(items, arms[first], arms[second], [0])
        actual = {"pairs": pair["both_graded"], "difference": pair["difference"], "interval": pair["interval"]}
        if actual != saved["paired_difference_in_credit"][f"{second} minus {first}"]:
            raise ValueError(f"Effort contrast differs for {second} minus {first}")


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
    verify_prompt_control()
    verify_effort_control()
    sys.stdout.write("Matched the hosted prompt control and the separate local effort comparisons.\n")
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
