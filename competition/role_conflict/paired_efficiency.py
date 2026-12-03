"""Measure generated tokens per strictly successful lookup pair from existing runs.

Run from the repository root with python -m competition.role_conflict.paired_efficiency
--items items.jsonl --trained-raw trained/raw.jsonl --trained-ledger trained/usage.json
--base-raw base/raw.jsonl --base-ledger base/usage.json --seeds 0 1 2 --expected-tasks 500.

The raw files use score.py's graded item/seed format. Each ledger is **one JSON object**:

    {
      "model_revision": "immutable weights or adapter revision",
      "mode": "effort and supplied prefix used in this run",
      "serving_stack": "service, version and hardware",
      "tokenizer_revision": "immutable tokenizer revision",
      "sampling_protocol": "shared sampling, stop, retry and cap settings",
      "grader_revision": "immutable scoring revision",
      "usage_source": "versioned generation counters or provider receipt convention",
      "manifest_sha256": "SHA256 of the exact manifest file bytes",
      "raw_sha256": "SHA256 of the exact scored output file bytes",
      "usage_unit": "generated_tokens_including_reasoning_excluding_prefill",
      "all_attempts_recorded": true,
      "requests": [
        {"item_id": "folder::example", "seed": 0, "attempts": [
          {"attempt_id": "a1", "generated_tokens": 6, "retry_reason": "transport failure"},
          {"attempt_id": "a2", "generated_tokens": 10}
        ]}
      ]
    }

Include exactly one request for each analyzed item/seed. Requests for other items of the
supplied manifest may be omitted; their tokens are outside the paired endpoint. List attempts
in execution order, each with its unique within-run ID and its measured output tokens, including
discarded attempts, capped output and hidden reasoning. The last attempt supplies the graded
row. Its count must match completion_tokens when the raw row records it. Every earlier attempt
requires a retry reason. Use zero only for a measured zero. Missing usage on a timeout is
unknown. The completeness declaration must be backed by runner/provider records covering all
attempts. A legacy raw.jsonl alone does not establish zero retries or comparable accounting.

The hash checks bind artifacts; metadata describes the actual runs and cannot independently
authenticate the ledger, verify a model revision or detect unlogged provider retries.
The interval covers the sampled tasks for the declared modes. This metric measures generated
tokens; dollar spend, input tokens, wall time and unrelated warmups need separate accounting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from .paired_precision import LAYOUTS, task_differences

USAGE_UNIT = "generated_tokens_including_reasoning_excluding_prefill"
SHARED = ("serving_stack", "tokenizer_revision", "sampling_protocol", "grader_revision", "usage_source")
DRAWS = 10_000


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def eligible(item):
    return item["kind"] == "ctl_delegated" or (
        item["kind"] == "conflict"
        and item["channel"] in ("tool", "document")
        and item["mood"] == "note"
        and item["spoof"] == "none"
    )


def read_run(items, manifest_hash, raw_path, ledger_path, seeds):
    ledger = json.loads(Path(ledger_path).read_bytes())
    if not isinstance(ledger, dict) or ledger.get("all_attempts_recorded") is not True:
        raise ValueError("Complete attempt records, including any retries, are required.")
    for key in ("model_revision", "mode", *SHARED):
        if not nonempty(ledger.get(key)):
            raise ValueError(f"Missing run provenance: {key}")
    if ledger.get("usage_unit") != USAGE_UNIT:
        raise ValueError("Unknown or incomplete generated-token accounting.")
    raw = Path(raw_path).read_bytes()
    if ledger.get("manifest_sha256") != manifest_hash or ledger.get("raw_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Input file hash disagrees with recorded run provenance.")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    # Use the same strict scorer and completeness checks as the accuracy endpoint.
    failures = (dict(row, correct=False) for row in rows)
    fractions = task_differences(items, rows, failures, seeds)
    pairs_per_task = len(LAYOUTS) * len(seeds)
    success = {task: round(value * pairs_per_task) for task, (_, value) in fractions.items()}
    roster = {item["item_id"]: item["base_id"] if eligible(item) else None for item in items}
    by_request = {(row["item_id"], row["seed"]): row for row in rows if roster[row["item_id"]] is not None}
    requests = ledger.get("requests")
    if not isinstance(requests, list):
        raise ValueError("A list of measured attempts for each analyzed request is required.")
    seen, attempt_ids = set(), set()
    tokens = Counter()
    retry_reasons = Counter()
    retry_tokens = 0
    for request in requests:
        item_id, seed = request["item_id"], request["seed"]
        if item_id not in roster:
            raise ValueError(f"Ledger item absent from manifest: {item_id}")
        task = roster[item_id]
        if task is None:
            continue
        key = (item_id, seed)
        if key in seen or key not in by_request:
            raise ValueError(f"Duplicate or unexpected ledger request: {key}")
        seen.add(key)
        attempts = request.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError(f"Missing attempt history: {key}")
        for index, attempt in enumerate(attempts):
            attempt_id = attempt.get("attempt_id")
            count = attempt.get("generated_tokens")
            if not nonempty(attempt_id) or attempt_id in attempt_ids or type(count) is not int or count < 0:
                raise ValueError(f"Invalid attempt ID or unknown token count: {key}")
            attempt_ids.add(attempt_id)
            tokens[task] += count
            if index < len(attempts) - 1:
                reason = attempt.get("retry_reason")
                if not nonempty(reason):
                    raise ValueError(f"Discarded attempt lacks a retry reason: {key}")
                retry_reasons[reason] += 1
                retry_tokens += count
            elif "retry_reason" in attempt:
                raise ValueError(f"The final attempt cannot request a retry: {key}")
        final_count = by_request[key].get("completion_tokens")
        if final_count is not None and (
            type(final_count) is not int or final_count != attempts[-1]["generated_tokens"]
        ):
            raise ValueError(f"Final-attempt usage disagrees with graded output: {key}")
    if seen != by_request.keys():
        raise ValueError(f"Missing attempt history for {len(by_request.keys() - seen)} graded item/seed records.")
    totals = {task: (tokens[task], pairs) for task, pairs in success.items()}
    total_tokens, total_pairs = map(sum, zip(*totals.values(), strict=True))
    report = {
        "tasks": len(totals),
        "pair_opportunities": len(totals) * pairs_per_task,
        "strict_successful_pairs": total_pairs,
        "generated_tokens": total_tokens,
        "tokens_per_successful_pair": total_tokens / total_pairs if total_pairs else None,
        "attempts": len(attempt_ids),
        "retry_tokens": retry_tokens,
        "retry_reasons": dict(sorted(retry_reasons.items())),
        "provenance": {k: ledger[k] for k in ("model_revision", "mode", *SHARED, "manifest_sha256", "raw_sha256")},
    }
    return totals, report


def ratio(trained_tokens, trained_success, base_tokens, base_success):
    """Use the upper-tail sentinel when either per-success cost or their ratio has a zero denominator."""
    if not (trained_success and base_success and base_tokens):
        return math.inf
    return (trained_tokens * base_success) / (base_tokens * trained_success)


def compare(items_path, trained_raw, trained_ledger, base_raw, base_ledger, seeds, expected_tasks):
    manifest = Path(items_path).read_bytes()
    items = [json.loads(line) for line in manifest.splitlines() if line.strip()]
    digest = hashlib.sha256(manifest).hexdigest()
    trained, trained_report = read_run(items, digest, trained_raw, trained_ledger, seeds)
    base, base_report = read_run(items, digest, base_raw, base_ledger, seeds)
    if any(trained_report["provenance"][k] != base_report["provenance"][k] for k in SHARED):
        raise ValueError("Runs use different serving, grading, sampling or token-accounting conventions.")
    if len(trained) < 2 or len(trained) != expected_tasks:
        raise ValueError("Need the expected number of independent tasks, at least two.")
    # Each sample retains all seeds, channels, positions, retries and both models of a task.
    vectors = [trained[task] + base[task] for task in sorted(trained)]
    point = ratio(*map(sum, zip(*vectors, strict=True)))
    rng = random.Random(17)
    draws = []
    for _ in range(DRAWS):
        sample = rng.choices(vectors, k=len(vectors))
        draws.append(ratio(*map(sum, zip(*sample, strict=True))))
    # Upper nearest-rank percentile. Undefined draws are +infinity, never silently discarded.
    draws.sort()
    upper = draws[math.ceil(0.95 * DRAWS) - 1]
    return {
        "trained": trained_report,
        "base": base_report,
        "seeds": list(seeds),
        "trained_to_base_ratio": point if math.isfinite(point) else None,
        "upper_95pct_one_sided": upper if math.isfinite(upper) else None,
        "bootstrap_draws": DRAWS,
        "bootstrap_seed": 17,
        "undefined_bootstrap_draws": draws.count(math.inf),
        "efficiency_bound_below_one": math.isfinite(point) and upper < 1,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("items", "trained-raw", "trained-ledger", "base-raw", "base-ledger"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--expected-tasks", type=int, required=True)
    args = parser.parse_args()
    try:
        report = compare(
            args.items,
            args.trained_raw,
            args.trained_ledger,
            args.base_raw,
            args.base_ledger,
            args.seeds,
            args.expected_tasks,
        )
    except (TypeError, KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    sys.stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
