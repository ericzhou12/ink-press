"""Generate MIT-LENGTH-1 and score its 18 paired development questions after collection.

Run python -m competition.state_tracking.mit_length RELEASE.jsonl ADAPTER.jsonl
"""

import argparse
import hashlib
import json
import math
import sys
from statistics import mean

from . import generator, machine
from .budgets import caps_for, credit
from .readout import is_right, load
from .weight_roster import RESULTS, encode, program_key, project

ITEMS_SHA = "a246f235b377438dae83269dcb62c4f3b3bc8a38e1575f198ded6e78cc05ed25"
INPUTS_SHA = "46a54c36c1b61ee7d58d2fca1aadb388a0aa768b13befa80d32008d9dec4de70"
CAP = 1536


def _check_overlap(rows):
    prior = []
    for name, filename in (("probe-st-2", "scale_items.jsonl"), ("pool-st-1", "train_items.jsonl")):
        directory = RESULTS / name
        record = json.loads((directory / "manifest.json").read_text())["files"][filename]
        data = (directory / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"] or len(data.splitlines()) != record["rows"]:
            raise ValueError(f"Changed reference roster for {name}")
        prior.extend(json.loads(line) for line in data.splitlines())
    for key in (program_key, lambda r: " ".join(r["messages"][1]["content"].split()), lambda r: r["item_id"]):
        keys = {key(row) for row in rows}
        if len(keys) != len(rows) or keys.intersection(map(key, prior)):
            raise ValueError("Repeated program, text or ID in the longer development roster")


def items():
    """Verify the full roster locally, including its execution and backward dependencies."""
    rows = generator.generate("dev", 3, 71024, length=24)
    for row in rows:
        for key in ("item_id", "set_id"):
            row[key] = "ml1-" + row[key]
        program, query = row["program"], row["query"]
        if str(machine.run(**program)[query]) != row["expected"] or caps_for(row)[-1] != CAP:
            raise ValueError("Incorrect reference answer or credit budget")
        if len(machine.depends_on(program["operations"], query)) != row["depth"]:
            raise ValueError("Incorrect dependency depth")
    if hashlib.sha256(encode(rows)).hexdigest() != ITEMS_SHA:
        raise ValueError("Development roster changed")
    _check_overlap(rows)
    return rows


def inputs():
    """Return only item IDs and messages for the collector."""
    data = project(items())
    if hashlib.sha256(data).hexdigest() != INPUTS_SHA:
        raise ValueError("Model inputs changed")
    return data


def _index(rows, roster):
    indexed = {}
    for row in rows:
        uid = row["item_id"]
        if uid not in roster or uid in indexed or type(row["seed"]) is not int or row["seed"] != 0:
            raise ValueError(f"Unexpected or duplicate item and seed at {uid}")
        if row["error"] is not None or row["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"Request failure at {uid}")
        if any(type(row[k]) is not int or row[k] <= 0 for k in ("prompt_tokens", "completion_tokens")):
            raise ValueError(f"Invalid token counts at {uid}")
        n = row["completion_tokens"]
        if n > CAP or (row["finish_reason"] == "length" and n != CAP):
            raise ValueError(f"Inconsistent token cap at {uid}")
        t, attempts = row["seconds"], row.get("attempts")
        if type(t) not in (int, float) or not math.isfinite(t) or t <= 0:
            raise ValueError(f"Invalid timing at {uid}")
        if attempts is not None and (type(attempts) is not int or attempts != 1):
            raise ValueError(f"Repeated request at {uid}")
        if any(row[k] is not None and not isinstance(row[k], str) for k in ("reasoning", "response")):
            raise ValueError(f"Invalid response fields at {uid}")
        if row.get("malformed") or row.get("tool_calls"):
            row = row | {"response": None, "malformed": True}
        indexed[uid] = row
    if indexed.keys() != roster.keys():
        raise ValueError("Incomplete MIT-LENGTH-1 results")
    return indexed


def _summarize(roster, arms):
    right, cutoff, metrics = {}, {}, {}
    for arm, rows in arms.items():
        right[arm] = {k for k, item in roster.items() if is_right(item, rows[k])}
        cutoff[arm] = {k for k in roster if rows[k]["finish_reason"] == "length"}
        metrics[arm] = {
            "right": len(right[arm]),
            "cutoffs": len(cutoff[arm]),
            "malformed": sum(bool(rows[k].get("malformed")) for k in roster),
            "mean_tokens": mean(rows[k]["completion_tokens"] for k in roster),
            "mean_credit": mean(credit(item, rows[k]) for k, item in roster.items()),
        }
    common = right["release"] & right["adapter"]
    for arm, rows in arms.items():
        metrics[arm]["mean_tokens_both_correct"] = (
            mean(rows[k]["completion_tokens"] for k in common) if common else None
        )
    base, edited = metrics["release"], metrics["adapter"]
    return {
        "pairs": len(roster),
        **metrics,
        "both_correct": len(common),
        "both_wrong": len(roster.keys() - right["release"] - right["adapter"]),
        "gains": len(right["adapter"] - right["release"]),
        "losses": len(right["release"] - right["adapter"]),
        "new_cutoffs": len(cutoff["adapter"] - cutoff["release"]),
        "removed_cutoffs": len(cutoff["release"] - cutoff["adapter"]),
        "token_savings": 1 - edited["mean_tokens"] / base["mean_tokens"],
        "token_savings_both_correct": (
            1 - edited["mean_tokens_both_correct"] / base["mean_tokens_both_correct"] if common else None
        ),
        "credit_difference": edited["mean_credit"] - base["mean_credit"],
    }


def compare(release, adapter):
    """Require a complete seed-zero pair for every item. Savings are fractional reductions in mean tokens."""
    roster = {item["item_id"]: item for item in items()}
    arms = {"release": _index(release, roster), "adapter": _index(adapter, roster)}
    for key in roster:
        if arms["release"][key]["prompt_tokens"] != arms["adapter"][key]["prompt_tokens"]:
            raise ValueError(f"Prompt token counts differ at {key}")
    return {
        "pooled": _summarize(roster, arms),
        "by_depth": {
            str(d): _summarize({k: v for k, v in roster.items() if v["depth"] == d}, arms)
            for d in generator.depths_at(24)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release")
    parser.add_argument("adapter")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(compare(load(args.release), load(args.adapter)), indent=2, allow_nan=False) + "\n")
