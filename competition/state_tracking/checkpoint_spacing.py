"""Explore two-step dependencies in the archived compact supervised replies. No model calls."""

import json
import re
import sys
from collections import Counter, defaultdict

from .machine import run
from .paired_readout import DEV, index_rows, verify_files
from .readout import is_right, load


def ledger(item, reply, stride):
    """Replay the first scheduled lines, carrying an unmentioned bin forward."""
    ops = item["program"]["operations"]
    state = dict(item["program"]["start"])
    result = {0: state}
    lines = reply["reasoning"].strip().splitlines()
    for line, step in zip(lines[: len(ops) // stride], range(stride, len(ops) + 1, stride), strict=True):
        number, entries = line.split(": ", 1)
        if number != str(step):
            raise ValueError("Unexpected step number")
        written = {}
        for entry in [] if entries == "same" else entries.split(", "):
            name, value = entry.split(" ")
            if name not in state or name in written or not re.fullmatch(r"-?[0-9]+", value):
                raise ValueError("Ambiguous assignment")
            written[name] = int(value)
        state = state | written
        result[step] = state
    return result


def access(operation):
    """Read and write sets. A copy overwrites its destination without reading it."""
    bins = operation["bins"]
    if operation["kind"] == "copy":
        return {bins[1]}, {bins[0]}
    return set(bins), set(bins)


def opening(start, first, second):
    _, writes = access(first)
    reads, overwrites = access(second)
    after_one = run(start, [first])
    target = run(after_one, [second])
    # A counterfactual read from the old state can produce a negative integer.
    old = run(start, [second], allow_negative=True)
    stale = after_one | {name: old[name] for name in overwrites}
    return bool(writes & reads), target, stale


def replay_errors(item, log):
    """Check whether exact continuation from each written state would change the queried value.

    Negative counts are permitted only for the arithmetic diagnostic. Flag impossible
    trajectories separately, including negatives already present at the checkpoint.
    """
    ops = item["program"]["operations"]
    changed, invalid = [], []
    for step in range(2, len(ops) + 1, 2):
        written = log[step]
        try:
            if min(written.values()) < 0:
                raise ValueError("Negative written count")
            end = run(written, ops[step:])
        except ValueError:
            invalid.append(step)
            end = run(written, ops[step:], allow_negative=True)
        if str(end[item["query"]]) != item["expected"]:
            changed.append(step)
    return changed, invalid


def analyze(items, arms):
    counts = defaultdict(Counter)
    by_set = defaultdict(Counter)
    for item in items:
        key = (item["item_id"], 0)
        ops = item["program"]["operations"]
        start = item["program"]["start"]
        linked, target, stale = opening(start, *ops[:2])
        label = "linked" if linked else "independent"
        truth = {step: run(start, ops[:step]) for step in range(2, len(ops) + 1, 2)}
        if len(ops) != 12 or str(truth[12][item["query"]]) != item["expected"]:
            raise ValueError("Unexpected development program")
        for arm, stride in (("c1", 1), ("c2", 2)):
            reply = arms[arm][key]
            log = ledger(item, reply, stride)
            observed = log[2]
            wrong = observed != target
            group = counts[arm + "_" + label]
            group["items"] += 1
            group["wrong"] += wrong
            group["distinct_stale_predictions"] += stale != target
            group["wrong_matching_stale"] += wrong and observed == stale
            if arm == "c2":
                by_set[item["set_id"]][label] += 1
                by_set[item["set_id"]][label + "_wrong"] += wrong
            mismatch = any(log[t] != reference for t, reference in truth.items())
            correct = is_right(item, reply)
            changed, invalid = replay_errors(item, log)
            outcome = "correct" if correct else "incorrect"
            group = counts[arm + "_" + outcome]
            group["total"] += 1
            group["changed_before_last"] += any(t < len(ops) for t in changed)
            group["changed_any"] += bool(changed)
            group["invalid"] += bool(invalid)
            group["wrong_state_only_off_path"] += mismatch and not changed
            group["off_path_with_invalid"] += mismatch and not changed and bool(invalid)
            counts[arm]["correct"] += correct
            counts[arm]["correct_with_state_error"] += correct and mismatch
            counts[arm]["all_even_states_correct"] += not mismatch
    for group in by_set.values():
        if not group["linked"] or not group["independent"]:
            raise ValueError("Missing within-set comparison")
        diff = group["linked_wrong"] * group["independent"] - group["independent_wrong"] * group["linked"]
        counts["c2_within_set"]["higher" if diff > 0 else "lower" if diff < 0 else "same"] += 1
    return dict(counts) | {"c2_by_set": dict(by_set)}


def archive():
    hashes = json.loads((DEV / "manifest.json").read_text())["sha256"]
    verify_files(DEV, hashes, ["release/items.jsonl"])
    items = load(DEV / "release/items.jsonl")
    arms = {}
    for arm in ("c1", "c2"):
        name = arm + "-sft-2"
        verify_files(DEV, hashes, [name + "/items.jsonl", name + "/replies.jsonl"])
        if load(DEV / name / "items.jsonl") != items:
            raise ValueError("Unexpected development items")
        arms[arm] = index_rows(items, load(DEV / name / "replies.jsonl"), seeds=[0])
    return analyze(items, arms)


if __name__ == "__main__":
    sys.stdout.write(json.dumps(archive(), indent=2, sort_keys=True) + "\n")
