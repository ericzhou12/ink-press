"""Offline analysis of RANK-DIRECTION-1 raw triplets, after archiving the evidence.

python -m competition.state_tracking.rank_readout DIR --revision FULL_LAUNCH_COMMIT
"""

import argparse
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path
from statistics import mean

from .budgets import paired_credit_difference
from .paired_readout import index_rows, verify_files
from .rank_direction import ARMS, RECIPE_SHA, TIMEOUTS, TRAIN_SEED, digest
from .readout import grade, load
from .shuffle_readout import DEV, ROSTER

MODEL = "/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
FILES = ("job.json", "items.jsonl", "inputs.jsonl", "replies.jsonl", "report.json", "training.json", "finished.json")


def summarize(items, arms):
    """Check the complete design before assigning grades. An empty common subset has no ordering."""
    if set(arms) != set(ARMS):
        raise ValueError("Expected exactly the three registered arms")
    indexed = {arm: index_rows(items, arms[arm], seeds=(0,)) for arm in ARMS}
    keys = [(item["item_id"], 0) for item in items]
    for key in keys:
        if len({indexed[a][key]["prompt_tokens"] for a in ARMS}) > 1:
            raise ValueError(f"Prompt lengths disagree at {key}")
        for a in ARMS:
            row = indexed[a][key]
            attempts = row.get("attempts")
            if attempts is not None and (type(attempts) is not int or attempts != 1):
                raise ValueError(f"Unexpected attempts at {key}")
            if row.get("malformed") and row["response"] is not None:
                raise ValueError(f"Inconsistent malformed turn at {key}")
    correct = {a: {k for k, ok in grade(items, arms[a]).items() if ok} for a in ARMS}
    common = set.intersection(*correct.values())
    cut = {a: {k for k in keys if indexed[a][k]["finish_reason"] == "length"} for a in ARMS}
    metrics = {}
    for arm in ARMS:
        sizes = {k: indexed[arm][k]["completion_tokens"] for k in keys}
        metrics[arm] = {
            "right": len(correct[arm]),
            "cutoffs": len(cut[arm]),
            "malformed": sum(bool(r.get("malformed")) for r in arms[arm]),
            "mean_credit": sum(768 - sizes[k] for k in correct[arm]) / (768 * len(keys)),
            "mean_tokens": mean(sizes.values()),
            "mean_tokens_common_correct": mean(sizes[k] for k in common) if common else None,
        }

    pairs = {}
    for new, base in combinations(ARMS, 2):
        delta = paired_credit_difference(items, arms[base], arms[new], [0])
        x, y = metrics[new], metrics[base]
        if delta["both_graded"] != len(keys) or not math.isclose(
            delta["difference"], x["mean_credit"] - y["mean_credit"], abs_tol=1e-14
        ):
            raise ValueError("Incomplete or inconsistent paired credit")
        pairs[f"{new}_minus_{base}"] = {
            "credit": delta,
            "net_correct": x["right"] - y["right"],
            "gains": len(correct[new] - correct[base]),
            "losses": len(correct[base] - correct[new]),
            "new_cutoffs": len(cut[new] - cut[base]),
            "removed_cutoffs": len(cut[base] - cut[new]),
            "mean_tokens": x["mean_tokens"] - y["mean_tokens"],
            "mean_tokens_common_correct": (
                x["mean_tokens_common_correct"] - y["mean_tokens_common_correct"] if common else None
            ),
        }
    primary = pairs["ordinary_minus_permuted"]
    tests = {
        "positive_lower_endpoint": primary["credit"]["interval"][0] > 0,
        "fewer_tokens": primary["mean_tokens"] < 0,
        "at_most_one_net_loss": primary["net_correct"] >= -1,
    }

    def increasing(metric):
        ordinary, permuted, reverse = (metrics[arm][metric] for arm in ARMS)
        return ordinary < permuted < reverse

    return {
        "triplets": len(keys),
        "common_correct": len(common),
        "arms": metrics,
        "differences": pairs,
        "primary_checks": tests,
        "primary_met": all(tests.values()),
        "length_increasing_overall": increasing("mean_tokens"),
        "length_increasing_common_correct": increasing("mean_tokens_common_correct") if common else None,
    }


def require_fields(record, expected, name):
    """JSON comparison distinguishes false, zero, and fractional seed or step values."""
    observed = {k: record.get(k) for k in expected}
    if json.dumps(observed, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError(f"Unregistered {name}")


def expected_settings(label):
    adapter = f"/mnt/halo/state_tracking/checkpoints/{label}/checkpoint-71"
    out = f"/mnt/halo/state_tracking/evals/{label}"
    settings = {
        "model": MODEL,
        "adapter": adapter,
        "temperature": 0.7,
        "max_tokens": 768,
        "seeds": [0],
        "extra_body": {"reasoning_effort": "minimal"},
        "generated": {
            "split": "dev",
            "item_seed": 0,
            "n_sets": 10,
            "draft_sentence": False,
            "sha256": ROSTER,
            "roster_sha256": ROSTER,
        },
    }
    args = ["python", "-u", "-m", "competition.role_conflict.replies", "--local-model", MODEL]
    args += ["--adapter", adapter, "--items", f"{out}/inputs.jsonl", "--out", f"{out}/replies.jsonl"]
    args += ["--seeds", "0", "--temperature", "0.7", "--max-tokens", "768", "--concurrency", "1"]
    return settings, [*args, "--retries", "1", "--extra-body", '{"reasoning_effort":"minimal"}']


def read_arm(folder, arm, revision, inputs, hashes):
    label = folder.name
    job = {"arm": arm, "label": label, "revision": revision, "hardware": "H200", "timeout": TIMEOUTS[arm]}
    require_fields(json.loads((folder / "job.json").read_text()), job, "worker")
    end = json.loads((folder / "finished.json").read_text())
    require_fields(end, job | {"replies": 60}, "completion")
    if digest((folder / "items.jsonl").read_bytes()) != ROSTER or load(folder / "inputs.jsonl") != inputs:
        raise ValueError("Development items or actual model prompts changed")
    settings, command = expected_settings(label)
    require_fields(json.loads((folder / "report.json").read_text()), settings, "generation settings")
    training = json.loads((folder / "training.json").read_text())
    expected = {
        "arm": arm,
        "revision": revision,
        "recipe_sha256": RECIPE_SHA,
        "training_seed": TRAIN_SEED,
        "data_sha256": hashes,
        "rows_sha256": hashes[f"{arm}.jsonl"],
        "validation_sha256": hashes["validation.jsonl"],
        "steps": 71,
        "collection": command,
    }
    require_fields(training, expected, "training or collection")
    times = (training["seconds_through_training"], end["elapsed_seconds"])
    if not all(type(t) in (int, float) for t in times) or not 0 < times[0] < times[1] <= job["timeout"]:
        raise ValueError("Invalid training or total time")
    checkpoint = training["checkpoint_sha256"]
    for name in ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json"):
        if not re.fullmatch("[0-9a-f]{64}", checkpoint.get(name, "")):
            raise ValueError(f"Missing checkpoint digest for {name}")
    return load(folder / "replies.jsonl"), checkpoint


def audit(root, revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Specify the full launch commit")
    archive = json.loads((root / "sha256.json").read_text())
    folders = {arm: root / f"rank-direction-1-{arm}" for arm in ARMS}
    verify_files(root, archive, [f"{folder.name}/{file}" for folder in folders.values() for file in FILES])
    pinned = DEV / "release/items.jsonl"
    if digest(pinned.read_bytes()) != ROSTER:
        raise ValueError("Changed reference roster")
    items = load(pinned)
    inputs = [{k: row[k] for k in ("item_id", "messages")} for row in items]
    hashes = json.loads((DEV.parent / "rank-direction-1/audit.json").read_text())["sha256"]
    rows, checkpoints = {}, {}
    for arm, path in folders.items():
        rows[arm], checkpoints[arm] = read_arm(path, arm, revision, inputs, hashes)
    if len({c["adapter_config.json"] for c in checkpoints.values()}) != 1:
        raise ValueError("Adapter configurations differ across arms")
    if len({c["adapter_model.safetensors"] for c in checkpoints.values()}) != len(ARMS):
        raise ValueError("Identical checkpoints require investigation before scoring")
    return {"revision": revision, "recorded_checkpoint_hashes": checkpoints, **summarize(items, rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.root, args.revision), indent=2, allow_nan=False) + "\n")
