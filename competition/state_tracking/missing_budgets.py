"""Bound token savings and correct counts using only the frozen held-out summary."""

import json
import sys
from hashlib import sha256
from itertools import groupby
from math import isclose
from pathlib import Path

from .budgets import CAPS

REPORT = Path(__file__).with_name("results") / "heldout-1/readout.json"
DIGEST = "45986c72e903dc8e972f5d93a81a5b028fe1c6fa479c104131f512cfd00b65cd"


def total(average, count):
    value = average * count
    if not isclose(value, round(value), abs_tol=1e-8, rel_tol=0):
        raise ValueError("The archived average does not recover an integer total")
    return round(value)


def bounds(arm):
    n, missing = arm["graded"], arm["absent"]
    if arm["failed"] or n != arm["collected"] or n + missing != arm["planned"]:
        raise ValueError("Each planned reply must be graded or missing")
    tokens = total(arm["generated_tokens_mean"], n)
    counts = {cap: total(arm["right_within_cap"][str(cap)], n) for cap in CAPS}
    if list(counts.values()) != sorted(counts.values()) or counts[CAPS[-1]] != arm["exact"]:
        raise ValueError("Cumulative counts must increase to the observed number correct")
    return {
        "token_range": [tokens, tokens + missing * CAPS[-1]],
        "correct_range": {cap: [count, count + missing] for cap, count in counts.items()},
    }


def margin(candidate, other, threshold):
    """Use the earlier measured count for GRPO and the later one for the comparator."""
    floor = max(c for c in candidate if c <= threshold)
    ceiling = min(c for c in other if c >= threshold)
    return candidate[floor][0] - other[ceiling][1]


def compare(candidate, other):
    lo, hi = candidate["token_range"]
    other_lo, other_hi = other["token_range"]
    a, b = candidate["correct_range"], other["correct_range"]
    thresholds = range(CAPS[0], CAPS[-1] + 1)
    intervals = []
    for ahead, group in groupby(thresholds, key=lambda t: margin(a, b, t) > 0):
        if ahead:
            values = list(group)
            intervals.append([values[0], values[-1]])
    return {
        "fraction_saved_range": [1 - hi / other_lo, 1 - lo / other_hi],
        "minimum_tokens_saved": other_lo - hi,
        "minimum_lead_at_grid": {cap: margin(a, b, cap) for cap in CAPS},
        "guaranteed_strict_lead_inclusive": intervals,
    }


def report(path=REPORT):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Expected the frozen HELDOUT-1 readout")
    data = {name: bounds(arm) for name, arm in json.loads(blob)["arms"].items()}
    return {"arms": data, "grpo_vs": {name: compare(data["grpo"], data[name]) for name in ("release", "sft")}}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2, allow_nan=False) + "\n")
