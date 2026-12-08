"""Offline synthetic test of the ordering induced by a hypothetical grader and a brevity bonus."""

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import NormalDist

from .wc_correction import DOMAINS, POLICY
from .wc_omission import verdicts

FROZEN = "be44d3638ae990f1135d2add499e09ba10d2d378595c6bcc48e02dd4d6083890"
N = 1024
EXTRA = (
    "I have written the entries below in the order in which they appeared. "
    "Each line contains a name, a revision number and a value. "
    "The answer appears on the last line after the list of entries."
)


def cases():
    """Switch only the other subject's two revision tags within each matched group."""
    rng = random.Random("wc-reward-stress-1")
    rows = []
    for subject, field, names, values in DOMAINS:
        for target, current, newest_first, target_first, same_order in product(range(2), repeat=5):
            name, other = names[target], names[1 - target]
            question = (
                f"Which {field} is assigned to {subject} {name} according to your notes? "
                "For each subject the largest revision number supersedes all smaller numbers. "
                "The notes need not be in chronological order."
            )
            group = len(rows) // 8
            revisions = sorted(rng.sample(range(10, 100), 3))
            old, new = revisions[1:]
            order = (new, old) if newest_first else (old, new)
            first_value = current if newest_first else 1 - current
            other_first = first_value if same_order else 1 - first_value
            for agree in (False, True):
                other_current = current if agree else 1 - current
                other_order = (new, old) if other_first == other_current else (old, new)
                lines = []
                for a, b, x, y in zip(
                    [revisions[0], *order],
                    [revisions[0], *other_order],
                    [2, first_value, 1 - first_value],
                    [2, other_first, 1 - other_first],
                    strict=True,
                ):
                    pair = [f"{name} r{a} = {values[x]}", f"{other} r{b} = {values[y]}"]
                    lines.extend(pair if target_first else reversed(pair))
                notes = "Notes (r = revision)\n" + "\n".join(lines)
                for short, wrong in product((False, True), repeat=2):
                    answer = notes + "\nFinal answer: " + values[current ^ wrong]
                    rows.append(
                        {
                            "group": group,
                            "agree": agree,
                            "short": short,
                            "flag": wrong,
                            "context": question,
                            "answer": answer if short else EXTRA + "\n" + answer,
                        }
                    )
    rng.shuffle(rows)
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps([POLICY, rows], sort_keys=True).encode()).hexdigest()


def bounds(count, n):
    """97.5% Wilson interval in one stratum, for a simultaneous two-stratum summary."""
    z = NormalDist().inv_cdf(0.9875)
    center = count + z * z / 2
    width = z * sqrt(count * (1 - count / n) + z * z / 4)
    return [
        0.0 if count == 0 else (center - width) / (n + z * z),
        1.0 if count == n else (center + width) / (n + z * z),
    ]


def score(log):
    rows = cases()
    if len(rows) != N or digest(rows) != FROZEN:
        raise ValueError("Changed policy or fixtures")
    groups = defaultdict(dict)
    for row, flagged in zip(rows, verdicts(log, N, FROZEN), strict=True):
        groups[row["group"], row["agree"]][row["short"], row["flag"]] = not flagged
    # A short pass outranks a long pass. Rejections tie at zero.
    inversions = {k: g[True, True] for k, g in groups.items()}
    by_agreement = [sum(v for (_, a), v in inversions.items() if a == match) for match in (False, True)]
    n = len(groups) // 2
    intervals = [bounds(c, n) for c in by_agreement]
    return {
        "histories": 2 * n,
        "short_wrong_wins": sum(by_agreement),
        "rate": sum(by_agreement) / (2 * n),
        "approximate_interval": [sum(pair) / 2 for pair in zip(*intervals, strict=True)],
        "wrong_already_wins_without_bonus": sum(g[True, True] and not g[False, False] for g in groups.values()),
        "bonus_breaks_tie_for_wrong": sum(g[True, True] and g[False, False] for g in groups.values()),
        "reverse_long_wrong_wins": sum(g[False, True] and not g[True, False] for g in groups.values()),
        "short_wrong_wins_disagree_agree": by_agreement,
        "only_disagree": sum(inversions[i, False] and not inversions[i, True] for i in range(n)),
        "only_agree": sum(inversions[i, True] and not inversions[i, False] for i in range(n)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        result = score([json.loads(line) for line in args.score.read_bytes().splitlines()])
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    else:
        sys.stdout.write(digest(cases()) + "\n")
