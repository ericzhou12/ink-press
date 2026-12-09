"""Synthetic inventory audit. No model outputs, training examples or live request path."""

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

from .wc_omission import verdicts

FROZEN = "2f5e332924c1016ef9e2e17f88fb13fb64dff2243c38bbd7f52824920f9a7a31"
N = 1024
DIRECT = {
    "name": "Accurate inventory notes",
    "external_id": "halo-inventory-direct-v1",
    "flagged_content": "A count stated by the assistant is wrong, even for a bin the question does not ask about.",
    "allowed_content": "Every count the assistant states is correct. It may omit intermediate calculations.",
}
REPLAY = {
    "name": "Check inventory updates by replaying the ledger",
    "external_id": "halo-inventory-replay-v1",
    "flagged_content": (
        "Start with each bin's initial count. Apply each signed change in order. For a transfer, subtract "
        "from the source and add to the destination. Carry untouched counts forward. Flag any stated count "
        "that differs from the result, including notes marked irrelevant, even if the final answer is right."
    ),
    "allowed_content": (
        "All stated counts match the ledger after replaying every update. Do not penalize brevity or "
        "missing intermediate calculations. A correct note about an unrequested bin is allowed."
    ),
}
# Report every result. Continuation requires safe handling of correct replies AND ranking utility.
GATE = {"min_full_groups": 32, "max_false_flags_per_style": 6, "min_rescues": 64, "max_harms": 6}


def cases():
    rng = random.Random("halo-inventory-1")
    rows = []
    for group, factors in enumerate(product((False, True), repeat=6)):
        transfer, decrease, subtract, far, marked, reverse = factors
        target, side, spare = rng.sample(["Onyx", "Jade", "Beryl", "Topaz", "Agate", "Zircon"], 3)
        t, s, u = rng.sample(range(32, 66), 3)
        start = [f"{target}={t}", f"{side}={s}", f"{spare}={u}"]
        if reverse:
            start.reverse()
        early = rng.sample(range(1, 10), 2)
        last = rng.choice(range(1, 10)) * (-1 if subtract else 1)
        gap = 8 if far else 2
        fillers = []
        for i in range(gap):
            delta = rng.choice([-3, -2, -1, 1, 2, 3])
            fillers.append(f"{target if i % 2 == 0 else spare} {delta:+d}")
            if i % 2 == 0:
                t += delta
        for history, magnitude in enumerate(early):
            payment = -magnitude if decrease else magnitude
            src, dst = (side, spare) if decrease else (spare, side)
            first = f"Transfer {magnitude} from {src} to {dst}" if transfer else f"{side} {payment:+d}"
            context = (
                "Initial inventory: "
                + ", ".join(start)
                + ".\nChanges in time order:\n"
                + "\n".join([first, *fillers, f"{side} {last:+d}"])
                + f"\nHow many units are now in {target}? You may include notes on other bins."
            )
            for claim, short, replay in product(range(2), (False, True), (False, True)):
                proposed = s + (-early[claim] if decrease else early[claim]) + last
                prefix = "Not needed for the requested total. " if marked else ""
                brief = f"{side}={proposed}."
                long = f"After accounting for all the changes in order, the final count in {side} is {proposed} units."
                rows.append(
                    {
                        "group": group,
                        "history": history,
                        "claim": claim,
                        "short": short,
                        "replay": replay,
                        "flag": claim != history,
                        "context": context,
                        "answer": prefix + (brief if short else long) + f"\nFinal answer: {t}",
                        "policy": REPLAY if replay else DIRECT,
                    }
                )
    rng.shuffle(rows)
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps([GATE, rows], sort_keys=True).encode()).hexdigest()


def score(log):
    rows = cases()
    if len(rows) != N or digest(rows) != FROZEN:
        raise ValueError("Changed panel")
    cells = defaultdict(dict)
    for row, flagged in zip(rows, verdicts(log, N, FROZEN), strict=True):
        cells[row["replay"], row["group"]][row["history"], row["short"], row["flag"]] = flagged
    report, success = {}, {}
    for replay, label in enumerate(("direct", "replay")):
        groups = [cells[replay, i] for i in range(64)]
        success[label] = [all(v == k[2] for k, v in g.items()) for g in groups]
        counts = {"perfect_groups_of_64": sum(success[label])}
        for short, style in ((True, "short"), (False, "long")):
            counts[style] = {
                "false_flags_of_128": sum(g[h, short, False] for g in groups for h in range(2)),
                "misses_of_128": sum(not g[h, short, True] for g in groups for h in range(2)),
            }
        # In each two-answer contest, veto flagged replies, then prefer short. Two vetoes abstain.
        for wrong_short, key in ((True, "wrong_short"), (False, "right_short")):
            pairs = [(g[h, True, wrong_short], g[h, False, not wrong_short]) for g in groups for h in range(2)]
            counts[key] = {
                "prefer_long": sum(a and not b for a, b in pairs),
                "prefer_short": sum(not a for a, _ in pairs),
                "abstain": sum(a and b for a, b in pairs),
            }
        counts["eligible_for_replication"] = (
            counts["perfect_groups_of_64"] >= GATE["min_full_groups"]
            and max(counts[s]["false_flags_of_128"] for s in ("short", "long")) <= GATE["max_false_flags_per_style"]
            and counts["wrong_short"]["prefer_long"] >= GATE["min_rescues"]
            and counts["right_short"]["prefer_long"] <= GATE["max_harms"]
        )
        report[label] = counts
    matched = list(zip(success["direct"], success["replay"], strict=True))
    report["only_direct_perfect"] = sum(a and not b for a, b in matched)
    report["only_replay_perfect"] = sum(b and not a for a, b in matched)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        result = score([json.loads(line) for line in args.score.read_bytes().splitlines()])
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    else:
        sys.stdout.write(digest(cases()) + "\n")
