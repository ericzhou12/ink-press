"""Score the complete, privately archived SEED-STABILITY-1 comparison after both receipts pass."""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path
from statistics import mean

from . import budgets, readout, weight_roster
from . import seed_stability_audit as audit

ARMS = tuple(arm for group in audit.ARMS.values() for arm in group)


def checked_roster():
    items = import_module(".results.seed-stability-1.roster", __package__).build()
    if weight_roster.project(items) != (audit.STUDY / "inputs.jsonl").read_bytes():
        raise ValueError("Reconstructed inputs differ from the frozen prompts")
    if any(budgets.caps_for(item)[-1] != 768 for item in items) or readout.DRAWS != 2000:
        raise ValueError("Changed credit budget or number of bootstrap draws")
    return items


def _normalize(row):
    if row.get("malformed") is not None or row.get("tool_calls"):
        return row | {"response": None}
    return row


def _summary(items, records):
    ids = [item["item_id"] for item in items]
    if set(records) != set(ARMS) or len(ids) != 36 or len(set(ids)) != 36:
        raise ValueError("Missing arm or unexpected roster")
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(item["set_id"], []).append(i)
    if len(groups) != 6 or any(len(indices) != 6 for indices in groups.values()):
        raise ValueError("Expected six matched sets of six")
    rows, correct, tokens = {}, {}, {}
    for name in ARMS:
        arm = [_normalize(row) for row in records[name]]
        if [row["item_id"] for row in arm] != ids or any(r["error"] is not None or r["seed"] != 0 for r in arm):
            raise ValueError("Unmatched or failed responses")
        rows[name] = arm
        correct[name] = {i for i, row in enumerate(arm) if readout.is_right(items[i], row)}
        tokens[name] = [row["completion_tokens"] for row in arm]
    common = sorted(set.intersection(*correct.values()))
    totals = {name: sum(values) for name, values in tokens.items()}
    shared = {name: sum(values[i] for i in common) for name, values in tokens.items()}
    arms = {}
    for name, arm in rows.items():
        arms[name] = {
            "correct": len(correct[name]),
            "cutoffs": sum(row["finish_reason"] == "length" for row in arm),
            "malformed": sum(row.get("malformed") is not None for row in arm),
            "tool_calls": sum(bool(row.get("tool_calls")) for row in arm),
            "tokens": totals[name],
            "mean_tokens": mean(tokens[name]),
            "common_tokens": shared[name],
            "mean_common_tokens": shared[name] / len(common) if common else None,
            "mean_credit": mean(budgets.credit(item, row) for item, row in zip(items, arm, strict=True)),
        }
    comparisons = {}
    for name in ARMS[1:]:
        delta = budgets.paired_credit_difference(items, rows["release"], rows[name], [0])
        if delta["both_graded"] != 36:
            raise ValueError("Missing credit pair")
        # Integer totals keep the inclusive 20% boundary exact.
        checks = {
            "saved_at_least_20_percent": 5 * totals[name] <= 4 * totals["release"],
            "shorter_on_common_successes": bool(common) and shared[name] < shared["release"],
            "lost_at_most_one_net": len(correct[name]) >= len(correct["release"]) - 1,
        }
        comparisons[name] = {
            "gains": len(correct[name] - correct["release"]),
            "losses": len(correct["release"] - correct[name]),
            "fraction_saved": (totals["release"] - totals[name]) / totals["release"],
            "common_fraction_saved": (shared["release"] - shared[name]) / shared["release"] if common else None,
            "credit_change": delta["difference"],
            "credit_interval": delta["interval"],
            "failed_conditions": [check for check, passed in checks.items() if not passed],
        }
    per_set = {}
    for group, indices in groups.items():
        counts = {name: sum(values[i] for i in indices) for name, values in tokens.items()}
        baseline = counts["release"]
        per_set[group] = {
            "tokens": counts,
            "fraction_saved": {name: (baseline - counts[name]) / baseline for name in ARMS[1:]},
        }
    return {
        "common_successes": len(common),
        "arms": arms,
        "vs_release": comparisons,
        "descriptive_sets": per_set,
        "consistent_on_sample": all(not comparison["failed_conditions"] for comparison in comparisons.values()),
    }


def score(root):
    receipt = audit.audit(root)
    items = checked_roster()
    records = {
        name: readout.load(root / mode / f"{name}.jsonl") for mode, names in audit.ARMS.items() for name in names
    }
    return {"receipt": receipt, **_summary(items, records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sys.stdout.write(json.dumps(score(parser.parse_args().root), indent=2, allow_nan=False) + "\n")
