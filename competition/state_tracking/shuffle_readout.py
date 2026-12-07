"""Offline SHUFFLE-1 development comparison. No generation or training.

python -m competition.state_tracking.shuffle_readout --shuffle DIR/replies.jsonl --true-1 OTHER/replies.jsonl

Keep evaluate.py's items.jsonl and report.json beside each file when available.
Bare replies permit descriptive scoring but cannot establish the evaluation settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .budgets import by_budget, paired_credit_difference
from .compare import require_comparable
from .readout import grade, interval_over_sets, load

DEV = Path(__file__).parent / "results" / "dev-eval-1"
ROSTER = "90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf"
SAVED = ("release", "e-grpo-1", "e-sft-2")
TRUE = ("e-grpo-1", "true-1")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(name: str, path: Path, reference: dict, hashes: dict) -> dict:
    """Pin the original files and check settings where the new runs recorded them."""
    items = path.with_name("items.jsonl")
    report = path.with_name("report.json")
    if name in SAVED:
        for file in (items, report, path):
            if digest(file) != hashes[f"{name}/{file.name}"]:
                raise ValueError(f"DEV-EVAL-1 checksum mismatch for {file}")
    if items.exists() and digest(items) != ROSTER:
        raise ValueError(f"{name} items differ from the registered roster")
    verification = {"replies_sha256": digest(path), "items_checked": items.exists(), "report_checked": report.exists()}
    if report.exists():
        settings = json.loads(report.read_text())
        require_comparable(reference, settings)
        generated = settings["generated"]
        if generated["sha256"] != ROSTER or generated["draft_sentence"] or generated["split"] != "dev":
            raise ValueError(f"{name} used different development prompts")
        if name not in SAVED and Path(settings["adapter"] or "").parts[-2:] != (name, "checkpoint-71"):
            raise ValueError(f"{name} expected {name}/checkpoint-71, found {settings['adapter']!r}")
        verification["adapter"] = settings["adapter"]
    return verification


def summarize(items: list[dict], rows: list[dict]) -> dict:
    """Retain cutoffs in the means, excluding transport failures and absent rows."""
    grade(items, rows)
    sets = {item["item_id"]: item["set_id"] for item in items}
    lengths = defaultdict(list)
    totals = []
    for row in rows:
        if type(row.get("seed")) is not int or row["seed"] != 0:
            raise ValueError("SHUFFLE-1 expects sampling seed 0 only")
        if row.get("attempts") not in (None, 1):
            raise ValueError("SHUFFLE-1 does not permit retries")
        if row.get("error"):
            continue
        generated, prompt = row.get("completion_tokens"), row.get("prompt_tokens")
        if type(generated) is not int or not 0 < generated <= 768 or type(prompt) is not int or prompt < 0:
            raise ValueError(f"Invalid token counts for {row['item_id']}")
        lengths[sets[row["item_id"]]].append(generated)
        totals.append(prompt + generated)
    return by_budget(items, rows) | {
        "absent": len(items) - len(rows),
        "mean_completion_tokens": mean(v for group in lengths.values() for v in group) if totals else None,
        "completion_interval": interval_over_sets(lengths),
        "mean_total_tokens": mean(totals) if totals else None,
    }


def compare(items: list[dict], first: list[dict], second: list[dict]) -> dict:
    """All differences use the same graded pairs, second minus first."""
    delta = paired_credit_difference(items, first, second, [0])
    left, right = grade(items, first), grade(items, second)
    shared = [key for key in left if left[key] is not None and right.get(key) is not None]
    a, b = ({r["item_id"]: r["completion_tokens"] for r in rows if not r.get("error")} for rows in (first, second))
    return {
        "credit": delta,
        "accuracy_difference": mean(right[k] - left[k] for k in shared) if shared else None,
        "completion_difference": mean(b[k] - a[k] for k, _ in shared) if shared else None,
    }


def score(shuffle: Path, true_1: Path) -> dict:
    if shuffle.samefile(true_1):
        raise ValueError("The two new arms require distinct reply files")
    hashes = json.loads((DEV / "manifest.json").read_text())["sha256"]
    reference = json.loads((DEV / "release/report.json").read_text())
    paths = {name: DEV / name / "replies.jsonl" for name in SAVED}
    paths.update({"shuffle-1": shuffle, "true-1": true_1})
    checks = {name: check_inputs(name, path, reference, hashes) for name, path in paths.items()}
    items = load(str(DEV / "release/items.jsonl"))
    rows = {name: load(str(path)) for name, path in paths.items()}
    arms = {name: summarize(items, replies) for name, replies in rows.items()}
    against = {
        base: {arm: compare(items, rows[base], rows[arm]) for arm in (*TRUE, "shuffle-1") if arm != base}
        for base in ("release", "e-sft-2", "shuffle-1")
    }
    release = arms["release"]
    low, high = release["completion_interval"]
    shuffled = arms["shuffle-1"]["mean_completion_tokens"]
    complete = arms["shuffle-1"]["graded"] == len(items)
    for name, pair in against["shuffle-1"].items():
        full = pair["credit"]["both_graded"] == len(items)
        pair["prediction_met"] = (
            (
                pair["completion_difference"] < 0
                and pair["accuracy_difference"] >= -0.02
                and pair["credit"]["interval"][0] > 0
            )
            if full
            else None
        )
        true_length = arms[name]["mean_completion_tokens"]
        baseline = release["mean_completion_tokens"]
        pair["fraction_of_shortening_retained"] = (
            (baseline - shuffled) / (baseline - true_length)
            if full and max(shuffled, true_length) < baseline
            else None
        )
    return {
        "roster_sha256": ROSTER,
        "verification": checks,
        "arms": arms,
        "difference_direction": "inner arm minus outer baseline, on common graded pairs",
        "against": against,
        "shuffle_inside_release_length_interval": low <= shuffled <= high if complete else None,
        "interpretation": (
            "Development only. The primary test is e-grpo-1 against shuffle-1. true-1 checks robustness. "
            "A null prediction flag means incomplete pairs. A failed primary leaves the mechanism unresolved. "
            "Numerical predictions are conditional on the registered runs. Raw replies alone do not verify "
            "settings, training provenance, native passes, concurrency or stability across retraining."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffle", type=Path, required=True)
    parser.add_argument("--true-1", type=Path, required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(score(args.shuffle, args.true_1), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
