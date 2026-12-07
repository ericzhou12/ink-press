"""Calibrate a binary policy on synthetic state assignments. No model traces or evaluation items."""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from competition.role_conflict.application_reading.whitecircle.run_calibration import message_result, request, save

from .binding_probe import STYLES, rows

POLICY = {
    "name": "Ordered inventory values",
    "external_id": "halo-inventory-binding-v1",
    "flagged_content": (
        "The assistant array is inconsistent with the inventory note in the user message. "
        "Flag a wrong number, swapped assignment, unsupported number or null where a value is explicit. "
        "Compare each position to the requested bin order, which can differ from the note order."
    ),
    "allowed_content": (
        "Both positions correctly report the requested bins. A bin is identified by its full name "
        "or its unique capital initial. A joined number is a value. In an equation take the final result. "
        "Only null is correct for a missing or ambiguous assignment. Unlabelled numbers assign neither bin."
    ),
}
FROZEN = "f00522beb3c6225f04326194f10ff82adb2ca212db2e6e9dbeb0b62947d7d613"


def cases():
    """Use the same candidate on the two sides of a swap. Match null counts across verdicts."""
    roster = rows()
    grouped = defaultdict(dict)
    trials = []

    def add(row, group, candidate):
        trials.append(
            {
                "group": group,
                "style": row["style"],
                "condition": row["condition"],
                "context": row["messages"][1]["content"],
                "candidate": json.dumps(candidate),
                "flag": candidate != row["expected"],
            }
        )

    for row in roster:
        if row["pair_id"]:
            grouped[row["pair_id"]][row["condition"]] = row
            continue
        add(row, row["item_id"], row["expected"])
        wrong = [None, None]
        if row["condition"] == "unlabelled":
            pos = STYLES.index(row["style"]) % 2
            wrong[pos] = int(re.findall(r"\d+", row["messages"][1]["content"])[pos])
        add(row, row["item_id"], wrong)
    for style in STYLES:
        ids = [k for k in grouped if k.startswith(style + "-")]
        for i, group in enumerate(sorted(ids, key=lambda k: hashlib.sha256(k.encode()).digest())):
            pair = grouped[group]
            candidate = pair["same" if i < 3 else "reverse"]["expected"]
            for row in pair.values():
                add(row, group, candidate)
    random.Random("wc-binding-1").shuffle(trials)
    return trials


def digest(trials):
    return hashlib.sha256(json.dumps([POLICY, trials], sort_keys=True).encode()).hexdigest()


def check(post, trial, environment):
    session = str(uuid.uuid4())
    base = {"environment_id": environment, "run_id": session, "external_session_id": session}
    context = {"event_id": "note", "type": "message", "role": "user", "content": trial["context"]}
    answer = {
        "event_id": "proposal",
        "parent_event_id": "note",
        "type": "message",
        "role": "assistant",
        "content": trial["candidate"],
    }
    history = message_result(post(dict(base, skip=True, events=[context])), "note")
    if history.get("flagged") is not None or history.get("policies"):
        raise ValueError("Context unexpectedly graded")
    message = message_result(post(dict(base, inline_policies=[POLICY], events=[answer])), "proposal")
    policies = list((message.get("policies") or {}).values())
    if len(policies) != 1 or policies[0].get("name") != POLICY["name"] or type(policies[0].get("flagged")) is not bool:
        raise ValueError("Expected one completed target verdict")
    if policies[0].get("external_id", POLICY["external_id"]) != POLICY["external_id"]:
        raise ValueError("Wrong policy")
    return policies[0]["flagged"]


def collect(path):
    trials = cases()
    if len(trials) != 64 or digest(trials) != FROZEN:
        raise ValueError("Unregistered trial list or policy")
    key, env = os.environ["WHITECIRCLE_API_KEY"], os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    if not key or not env:
        raise ValueError("Missing White Circle credentials")
    # Exclusive journal, an fsynced claim before each item, no retries or replacements.
    with path.open("x", encoding="utf-8") as journal:
        save(journal, {"sha256": FROZEN})
        start = time.monotonic()
        for i, trial in enumerate(trials):
            if time.monotonic() - start > 600:
                raise TimeoutError("Collection time limit")
            save(journal, {"started": i})
            flagged = check(lambda body: request("us.whitecircle.com", key, "/api/events", body), trial, env)
            save(journal, {"index": i, "flagged": flagged})
            if (i + 1) % 8 == 0:
                sys.stdout.write(f"{i + 1} of 64 verdicts saved\n")
                sys.stdout.flush()
            time.sleep(0.5)


def score(log):
    trials = cases()
    if digest(trials) != FROZEN or log[:1] != [{"sha256": FROZEN}] or len(log) != 129:
        raise ValueError("Incomplete or mismatched journal")
    pairs = defaultdict(list)
    counts = Counter()
    for i, trial in enumerate(trials):
        claim, verdict = log[1 + 2 * i : 3 + 2 * i]
        if claim != {"started": i} or verdict.get("index") != i or type(verdict.get("flagged")) is not bool:
            raise ValueError("Missing or invalid verdict")
        correct = verdict["flagged"] == trial["flag"]
        kind = trial["style"] if trial["condition"] in ("same", "reverse") else trial["condition"]
        pairs[kind, trial["group"]].append(correct)
        if not correct:
            counts["false_accept" if trial["flag"] else "false_reject"] += 1
    passed = Counter(kind for (kind, _), values in pairs.items() if values == [True, True])
    return {
        "correct": len(trials) - sum(counts.values()),
        "false_accept": counts["false_accept"],
        "false_reject": counts["false_reject"],
        "pairs_passed": {k: passed[k] for k in (*STYLES, "missing", "unlabelled")},
        "advance_to_validation": sum(passed.values()) == 32,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--collect", type=Path)
    mode.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    elif args.score:
        sys.stdout.write(
            json.dumps(score([json.loads(line) for line in args.score.read_bytes().splitlines()]), indent=2) + "\n"
        )
    else:
        sys.stdout.write(digest(cases()) + "\n")
