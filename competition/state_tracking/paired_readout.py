"""Audit a completed PAIRED-DEV-1 after preserving the raw files and sha256.json.

python -m competition.state_tracking.paired_readout DIR
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

from .budgets import paired_credit_difference
from .evaluate import build_report
from .readout import load

DEV = Path(__file__).parent / "results" / "dev-eval-1"
SOURCE = "1fae2443dedd4a7cc1676112128d00df1c5198b0"
SEEDS = [0, 1, 2]
FIELDS = ("response", "reasoning", "finish_reason", "prompt_tokens", "completion_tokens")
SETTINGS = ("model", "adapter", "temperature", "max_tokens", "extra_body", "generated")
ARMS = {"release": "release", "adapter": "e-grpo-1"}
FILES = ["job.json", "finished.json", "compare.json"] + [
    f"{arm}/{name}" for arm in ARMS for name in ("items.jsonl", "replies.jsonl", "report.json")
]


def verify_files(folder, hashes, names):
    for name in names:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != hashes.get(name):
            raise ValueError(f"Unverified file {name}")


def index_rows(items, rows, *, seeds=tuple(SEEDS)):
    """Reject incomplete or invalid requests before matching, including bool seeds and silent duplicates."""
    planned = {(item["item_id"], seed) for item in items for seed in seeds}
    indexed = {}
    for r in rows:
        key = r["item_id"], r["seed"]
        if type(key[1]) is not int or key not in planned or key in indexed:
            raise ValueError(f"Unexpected or duplicate pair {key}")
        if r["error"] is not None or r["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"Request failure {key}")
        for field in ("completion_tokens", "prompt_tokens"):
            if type(r[field]) is not int or r[field] <= 0:
                raise ValueError(f"Invalid {field} at {key}")
        if r["completion_tokens"] > 768 or (r["finish_reason"] == "length" and r["completion_tokens"] != 768):
            raise ValueError(f"Inconsistent token limit at {key}")
        if type(r["seconds"]) not in (float, int) or not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
            raise ValueError(f"Invalid timing at {key}")
        if any(r[f] is not None and not isinstance(r[f], str) for f in ("response", "reasoning")):
            raise ValueError(f"Unexpected response type at {key}")
        indexed[key] = r
    if indexed.keys() != planned:
        raise ValueError(f"Missing {len(planned - indexed.keys())} pairs")
    return indexed


def reference(name, items):
    manifest = json.loads((DEV / "manifest.json").read_text())
    archived = manifest["sha256"] | manifest["seeds_1_and_2"]["sha256"]
    rows = []
    for folder in (name, name + "-s12"):
        verify_files(DEV, archived, [f"{folder}/{f}" for f in ("items.jsonl", "replies.jsonl", "report.json")])
        if load(DEV / folder / "items.jsonl") != items:
            raise ValueError(f"Different archive roster for {folder}")
        rows.extend(load(DEV / folder / "replies.jsonl"))
    return index_rows(items, rows), json.loads((DEV / (name + "-s12") / "report.json").read_text())


def read_arm(root, arm, items):
    previous, settings = reference(ARMS[arm], items)
    folder = root / arm
    report = json.loads((folder / "report.json").read_text())
    roster_hash = hashlib.sha256((folder / "items.jsonl").read_bytes()).hexdigest()
    if roster_hash != settings["generated"]["sha256"] or any(report[k] != settings[k] for k in SETTINGS):
        raise ValueError(f"Different weights, roster or generation settings for {arm}")
    if report["seeds"] != SEEDS or any(type(s) is not int for s in report["seeds"]):
        raise ValueError("Different seed schedule")
    rows = load(folder / "replies.jsonl")
    current = index_rows(items, rows)
    expected = json.loads(json.dumps(build_report(items, rows, SEEDS)))
    if any(report[k] != value for k, value in expected.items()):
        raise ValueError(f"Score report disagrees with raw replies for {arm}")
    matches = {f: sum(r[f] == previous[key][f] for key, r in current.items()) for f in FIELDS}
    matches["all_fields"] = sum(all(r[f] == previous[key][f] for f in FIELDS) for key, r in current.items())
    return current, matches


def summarize(items, arms, seeds):
    keys = [(i["item_id"], s) for i in items for s in seeds]
    expected = {i["item_id"]: i["expected"] for i in items}
    result, right = {}, {}
    for arm, rows in arms.items():
        # Independent calculation in integer token units, even when a cutoff contains the correct string.
        right[arm] = {
            k
            for k in keys
            if rows[k]["finish_reason"] == "stop" and (rows[k]["response"] or "").strip() == expected[k[0]]
        }
        result[arm] = {
            "right_count": len(right[arm]),
            "cut_off": sum(rows[k]["finish_reason"] == "length" for k in keys),
            "malformed": sum(bool(rows[k].get("malformed")) for k in keys),
            "mean_credit": sum(768 - rows[k]["completion_tokens"] for k in right[arm]) / (768 * len(keys)),
            "mean_generated_tokens": mean(rows[k]["completion_tokens"] for k in keys),
            "mean_total_tokens": mean(rows[k]["prompt_tokens"] + rows[k]["completion_tokens"] for k in keys),
            "mean_seconds": mean(rows[k]["seconds"] for k in keys),
        }
    a, b = arms["release"], arms["adapter"]
    if any(a[k]["prompt_tokens"] != b[k]["prompt_tokens"] for k in keys):
        raise ValueError("Prompt token counts differ across arms")
    paired = paired_credit_difference(items, [a[k] for k in keys], [b[k] for k in keys], seeds)
    delta = result["adapter"]["mean_credit"] - result["release"]["mean_credit"]
    if not math.isclose(delta, paired["difference"], abs_tol=1e-14):
        raise ValueError("Independent credit check failed")
    return result | {
        "paired": paired,
        "gains": len(right["adapter"] - right["release"]),
        "losses": len(right["release"] - right["adapter"]),
        "shorter": sum(b[k]["completion_tokens"] < a[k]["completion_tokens"] for k in keys),
        "generated_token_reduction": 1
        - result["adapter"]["mean_generated_tokens"] / result["release"]["mean_generated_tokens"],
    }


def audit(root):
    verify_files(root, json.loads((root / "sha256.json").read_text()), FILES)
    job = json.loads((root / "job.json").read_text())
    end = json.loads((root / "finished.json").read_text())
    if job != {"revision": SOURCE, "label": "paired-dev-1", "hardware": "H200", "timeout": 29000}:
        raise ValueError("Unregistered worker")
    if any(end[k] != v for k, v in job.items()) or not 0 < end["elapsed_seconds"] <= job["timeout"]:
        raise ValueError("Missing or inconsistent completion record")
    items = load(root / "release/items.jsonl")
    arms, matches = {}, {}
    for arm in ARMS:
        arms[arm], matches[arm] = read_arm(root, arm, items)
    result = summarize(items, arms, SEEDS)
    compare = json.loads((root / "compare.json").read_text())
    if any(compare[k] != v for k, v in result["paired"].items()):
        raise ValueError("Worker comparison disagrees with raw replies")
    return {
        "pooled": result,
        "by_seed": {s: summarize(items, arms, [s]) for s in SEEDS},
        "matches_prior_by_field": matches,
        "elapsed_seconds": end["elapsed_seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sys.stdout.write(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False) + "\n")
