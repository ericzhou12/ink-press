"""Retrospective sensitivity of the token gain to repeated arithmetic in the training pool.

python -BS -m competition.state_tracking.arithmetic_transfer
"""

import json
import sys
from collections import Counter
from statistics import mean

from . import budget_frontier, seed_recount, seed_stability_audit
from .generator import generate
from .machine import run
from .paired_readout import index_rows, verify_files
from .readout import is_right, load
from .weight_roster import RESULTS


def arithmetic(item):
    """Trace one answer backwards, then replay it from one initial value. Strip amounts and routes."""
    program = item["program"]
    name = item["query"]
    path = []
    for op in reversed(program["operations"]):
        kind, bins = op["kind"], op["bins"]
        if name not in bins:
            continue
        if kind == "swap":
            name = bins[1 - bins.index(name)]
        elif kind == "copy":
            if name == bins[0]:
                name = bins[1]
        elif kind == "double":
            path.append(("D", 0))
        elif kind == "move":
            path.append(("-" if name == bins[0] else "+", op["amount"]))
        elif kind in ("add", "remove"):
            path.append(("+" if kind == "add" else "-", op["amount"]))
        else:
            raise ValueError("Unknown update")
    value = program["start"][name]
    for sign, amount in reversed(path):
        value = 2 * value if sign == "D" else value + (amount if sign == "+" else -amount)
    if value != run(**program)[item["query"]] or str(value) != item["expected"]:
        raise ValueError("Arithmetic path differs from the full simulator or archived key")
    return "".join(step for step, _ in reversed(path))


def summarize(items, keys, left, right):
    matched = [k for k in keys if k in left and k in right]
    if not matched:
        raise ValueError("No shared replies")
    both = [k for k in matched if all(is_right(items[k[0]], side[k]) for side in (left, right))]

    def tokens(side, chosen):
        return sum(side[k]["completion_tokens"] for k in chosen)

    def credit(side, default):
        return sum(
            default if k not in side else (768 - side[k]["completion_tokens"] if is_right(items[k[0]], side[k]) else 0)
            for k in keys
        )

    def arm(side):
        return {
            "right": sum(is_right(items[k[0]], side[k]) for k in matched),
            "cutoffs": sum(side[k]["finish_reason"] == "length" for k in matched),
            "mean_tokens": mean(side[k]["completion_tokens"] for k in matched),
        }

    return {
        "eligible_prompts": len({k[0] for k in keys}),
        "depths": dict(sorted(Counter(items[key]["depth"] for key in {k[0] for k in keys}).items())),
        "scheduled": len(keys),
        "matched": len(matched),
        "comparison": arm(left),
        "grpo": arm(right),
        "saved_fraction": 1 - tokens(right, matched) / tokens(left, matched),
        "joint_successes": len(both),
        "joint_shorter": sum(right[k]["completion_tokens"] < left[k]["completion_tokens"] for k in both),
        "joint_saved_fraction": 1 - tokens(right, both) / tokens(left, both) if both else None,
        "worst_credit_gain": (credit(right, 0) - credit(left, 768)) / (768 * len(keys)),
    }


def heldout():
    folder = RESULTS / "heldout-1"
    manifest = json.loads((folder / "manifest.json").read_text())
    verify_files(folder, manifest["sha256"], manifest["sha256"])
    items = generate("heldout", 10, 0)
    arms = {}
    for name in ("release", "e-grpo-1", "e-sft-2"):
        if items != load(folder / name / "items.jsonl"):
            raise ValueError("Changed held-out questions")
        saved = manifest["arms"][name]["saved"]
        arms[name] = index_rows(items[:saved], load(folder / name / "replies.jsonl"), seeds=[0])
    return {i["item_id"]: i for i in items}, arms


def report():
    pool = generate("train", 50, 0)
    if pool != load(RESULTS / "pool-st-1/train_items.jsonl"):
        raise ValueError("Unexpected training or validation question")
    known = {arithmetic(i) for i in pool}
    result = {"reference_prompts": len(pool), "unique_reference_paths": len(known)}

    substrings = {p[a:b] for p in known for a in range(len(p) + 1) for b in range(a, len(p) + 1)}

    def compare(items, left, right, seeds):
        paths = {key: arithmetic(item) for key, item in items.items()}
        return {
            name: summarize(
                items, [(key, s) for key, path in paths.items() if path not in exclude for s in seeds], left, right
            )
            for name, exclude in (("absent", known), ("absent_even_as_substring", substrings))
        }

    items, arms = budget_frontier.archive()
    result["development"] = compare(items, arms["release"], arms["e-grpo-1"], (0, 1, 2))
    for name in budget_frontier.SUPERVISED:
        result["development_vs_" + name] = compare(items, arms[name], arms["e-grpo-1"], (0,))
    items, arms = heldout()
    for name in ("release", "e-sft-2"):
        result["heldout_vs_" + name] = compare(items, arms[name], arms["e-grpo-1"], (0,))
    root = seed_recount.STUDY / "raw"
    seed_stability_audit.audit(root)
    rows = seed_recount.roster()
    items = {i["item_id"]: i for i in rows}
    arms = {
        key: index_rows(rows, load(root / folder / f"{key}.jsonl"), seeds=[0])
        for key, folder in seed_recount.ARMS.items()
    }
    for name in seed_recount.SEEDS:
        result["fresh_" + name] = compare(items, arms["release"], arms[name], (0,))
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2, allow_nan=False) + "\n")
