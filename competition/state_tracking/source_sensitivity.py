"""Audit the two-source design before collection, without model replies or answer files.

python -BS -m competition.state_tracking.source_sensitivity
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict

from . import machine, two_sources, weight_roster

REQUEST_SHA = "05ac800ffddf7b78f0f0fb88a0b255424a4dba32317b910aa6c9f166c9793be2"


def derivatives(operations, query):
    """Exact affine coefficients of starting counts and amounts in the requested sum.

    Propagate a unit of weight from each final bin backwards. A move that feeds both
    terms can cancel. A copy can make one earlier update count twice.
    """
    weights = Counter(query)
    amounts = {}
    for index in reversed(range(len(operations))):
        op = operations[index]
        kind = op["kind"]
        a, *rest = op["bins"]
        if kind == "copy":
            weights[rest[0]] += weights[a]
            weights[a] = 0
        elif kind == "swap":
            b = rest[0]
            weights[a], weights[b] = weights[b], weights[a]
        elif kind == "move":
            amounts[index] = weights[rest[0]] - weights[a]
        elif kind == "double":
            weights[a] *= 2
        elif kind in ("add", "remove"):
            amounts[index] = weights[a] if kind == "add" else -weights[a]
        else:
            raise ValueError("Unknown operation")
    return +weights, amounts


def fingerprint(row):
    ops = row["program"]["operations"]
    a, b = row["query"]
    paths = [set(machine.depends_on(ops, name)) for name in (a, b)]
    roots, coefficients = derivatives(ops, (a, b))
    if sorted(roots.values()) != {1: [2], 2: [1, 1]}[row["sources"]]:
        raise ValueError("Unexpected source weights")
    effective = tuple(sorted(abs(v) for v in coefficients.values() if v))
    return (
        len(set.union(*paths)),
        tuple(sum("amount" in ops[i] for i in path) for path in paths),
        len(set.intersection(*paths)),
        effective,
    )


def audit():
    rows = two_sources.build()
    if hashlib.sha256(weight_roster.project(rows)).hexdigest() != REQUEST_SHA:
        raise ValueError("Unexpected request file")
    groups = defaultdict(list)
    for row in rows:
        groups[row["block"], row["sources"]].append(fingerprint(row))
    totals = {s: Counter() for s in (1, 2)}
    matched = 0
    for block in range(two_sources.BLOCKS):
        signatures = []
        for source, total in totals.items():
            values = groups[block, source]
            if len(values) != 4 or len(set(values)) != 1:
                raise ValueError("Expected four edits of the same program")
            signatures.append(values[0])
            depth, counts, shared, effective = values[0]
            total.update(
                relevant_steps=depth,
                arithmetic_visits=sum(counts),
                shared_steps=shared,
                nonzero_amounts=len(effective),
                doubled_amounts=effective.count(2),
                zero_amount_programs=int(not effective),
                absolute_weight=sum(effective),
            )
        left, right = signatures
        if left[:2] != right[:2]:
            raise ValueError("Mismatched step or per-route arithmetic counts")
        matched += left[3] == right[3]
    return {"programs": two_sources.BLOCKS, "same_absolute_coefficients": matched, "totals_by_sources": totals}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), sort_keys=True, indent=2) + "\n")
