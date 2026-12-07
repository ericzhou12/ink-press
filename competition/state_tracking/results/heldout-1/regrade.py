"""Recompute HELDOUT-1 from the saved replies, including the two interrupted jobs."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from competition.state_tracking.budgets import by_budget, paired_credit_difference
from competition.state_tracking.readout import grade, load

ROOT = Path(__file__).resolve().parent
MODELS = {"release": "release", "grpo": "e-grpo-1", "sft": "e-sft-2"}


def main():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for path, digest in manifest["sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"File differs from archived run: {path}")
    items = load(ROOT / "release/items.jsonl")
    planned = [(i["item_id"], 0) for i in items]
    arms, grades, replies = {}, {}, {}
    for name, folder in MODELS.items():
        run = ROOT / folder
        record = manifest["arms"][folder]
        if load(run / "items.jsonl") != items or len(items) != record["scheduled"]:
            raise ValueError(f"Different roster for {name}")
        replies[name] = load(run / "replies.jsonl")
        grades[name] = grade(items, replies[name])
        if list(grades[name]) != planned[: record["saved"]]:
            raise ValueError(f"Unexpected order or coverage for {name}")
        report = by_budget(items, replies[name])
        arms[name] = {
            "complete": record["state"] == "completed",
            "collected": len(replies[name]),
            "absent": len(items) - len(replies[name]),
            "planned": len(items),
            "failed": report["failed"],
            "cut_off": report["cut_off"],
            "accuracy": report["right"],
            "credit": report["mean_credit"],
            "credit_95_interval": report["mean_credit_interval"],
            "right_within_cap": report["right_within_cap"],
            **summary(replies[name], grades[name], set(planned)),
        }

    paired = {}
    for before, after in (("release", "grpo"), ("sft", "grpo"), ("release", "sft")):
        a, b = arms[before], arms[after]
        pairs = [(grades[before].get(k), grades[after].get(k)) for k in planned]
        observed = [(x, y) for x, y in pairs if x is not None and y is not None]
        delta = b["exact"] - a["exact"]
        n = len(items)
        paired[f"{after}_vs_{before}"] = {
            **paired_credit_difference(items, replies[before], replies[after], [0]),
            "first_right_only": sum(x and not y for x, y in observed),
            "second_right_only": sum(y and not x for x, y in observed),
            "accuracy_bounds_with_missing": [(delta - (n - a["graded"])) / n, (delta + n - b["graded"]) / n],
        }

    shared = {k for k in planned if all(g.get(k) is not None for g in grades.values())}
    sets = defaultdict(set)
    for item in items:
        sets[item["set_id"]].add((item["item_id"], 0))
    groups = {
        "common_items": shared,
        "complete_common_sets": set().union(*(s for s in sets.values() if s <= shared)),
        "exploratory_all_correct": {k for k in shared if all(g[k] for g in grades.values())},
    }
    result = {"arms": arms, "paired": paired}
    for group, keys in groups.items():
        result[group] = {m: summary(replies[m], grades[m], keys) for m in MODELS}
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


def summary(rows, grades, keys):
    matched = [r for r in rows if not r.get("error") and (r["item_id"], r["seed"]) in keys]
    return {
        "graded": len(matched),
        "exact": sum(grades[r["item_id"], r["seed"]] for r in matched),
        "generated_tokens_mean": mean(r["completion_tokens"] for r in matched) if matched else None,
        "total_tokens_mean": mean(r["completion_tokens"] + r["prompt_tokens"] for r in matched) if matched else None,
    }


if __name__ == "__main__":
    main()
