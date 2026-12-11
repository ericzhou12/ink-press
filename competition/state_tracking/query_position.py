"""Supplementary within-target checks for the query-switch experiment."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from . import query_readout as audit
from . import query_switch


def summaries(roster, data):
    """Keep the paired measurements without exporting the prompts or generated text."""
    rows = audit.score(roster, data)
    for item, row in zip(roster, rows, strict=True):
        row["item_id"] = item["item_id"]
        row["prompt_tokens"] = data["release"][item["item_id"]]["prompt_tokens"]
        for arm in audit.ARMS:
            del row[arm]["answer"]
    return rows


def positions(rows):
    """Pair each target with itself when its position in the opening list changes."""
    targets = {item["item_id"]: item["query"] for item in query_switch.build()}
    grouped = audit.group([dict(r, query=targets[r["item_id"]]) for r in rows], ("block", "query"))
    pairs = [sorted(pair, key=lambda r: r["position"]) for pair in grouped]
    if len(pairs) != 36 or any(len(p) != 2 or p[0]["position"] != 1 or p[1]["position"] == 1 for p in pairs):
        raise ValueError("Need both orders of every target")
    return pairs


def delta_intervals(blocks):
    """Resample whole four-question programs, with six programs per depth per draw."""
    strata = []
    for depth in query_switch.DEPTHS:
        values = []
        for block in blocks:
            if block[0]["depth"] == depth:
                values.append(
                    tuple(sum((1 if r["position"] > 1 else -1) * r[arm]["right"] for r in block) for arm in audit.ARMS)
                )
        if len(values) != 6:
            raise ValueError("Incomplete strata")
        strata.append(values)
    rng = random.Random(0)
    draws = {arm: [] for arm in audit.ARMS}
    for _ in range(10000):
        sample = [v for stratum in strata for v in rng.choices(stratum, k=6)]
        for arm, counts in zip(audit.ARMS, zip(*sample, strict=True), strict=True):
            draws[arm].append(sum(counts) / 36)
    return {arm: [sorted(v)[249], sorted(v)[9749]] for arm, v in draws.items()}


def omission(rows):
    """Evaluate sensitivity of the three registered inequalities to removing one program."""
    pairs = audit.paired(audit.group(rows, ("block", "order")))
    later = [r for r in rows if r["position"] > 1]
    joint = audit.totals([r for r in later if all(r[a]["right"] for a in audit.ARMS)])
    pair_delta = pairs["grpo"] - pairs["release"]
    later_delta = sum(r["grpo"]["right"] - r["release"]["right"] for r in later)
    return {
        "pair_delta": pair_delta,
        "later_delta": later_delta,
        "later_joint_saving": joint["saving"],
        "supports_sample_criterion": (
            pair_delta >= 0 and later_delta >= 0 and 5 * joint["grpo"]["tokens"] <= 4 * joint["release"]["tokens"]
            if joint["n"]
            else None
        ),
    }


def diagnose(rows):
    pairs = positions(rows)
    blocks = audit.group(rows, ("block",))
    result = {}
    for arm in audit.ARMS:
        outcome = Counter((first[arm]["right"], later[arm]["right"]) for first, later in pairs)
        result[arm] = {
            "both": outcome[True, True],
            "first_only": outcome[True, False],
            "later_only": outcome[False, True],
            "neither": outcome[False, False],
            "later_minus_first": (outcome[False, True] - outcome[True, False]) / len(pairs),
        }
    lengths = [abs(first["prompt_tokens"] - later["prompt_tokens"]) for first, later in pairs]
    return {
        "same_target": result,
        "later_minus_first_bootstrap_95": delta_intervals(blocks),
        "different_prompt_lengths": sum(diff != 0 for diff in lengths),
        "max_prompt_length_difference": max(lengths),
        "first_joint_success": audit.totals([f for f, _ in pairs if all(f[a]["right"] for a in audit.ARMS)]),
        "omit_program": {
            str(block[0]["block"]): omission([r for other in blocks if other is not block for r in other])
            for block in blocks
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--score-sha256", required=True)
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    measurements = summaries(query_switch.build(), audit.load(args.folder, args.score_sha256))
    output = diagnose(measurements)
    if args.measurements:
        with args.measurements.open("x") as stream:
            for row in measurements:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    sys.stdout.write(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
