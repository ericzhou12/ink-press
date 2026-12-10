"""Synthetic histories for measuring the effect of authoritative state evidence."""

import random

from .machine import OPERATIONS, run

NAMES = tuple("ABCDE")
KINDS = ("add", "remove", "move", "copy", "swap", "double")
CODES = dict(zip(KINDS, ("INC", "DEC", "MOVE", "COPY", "SWAP", "DOUBLE"), strict=True))
VENUES = dict(zip(NAMES, ("Fox", "Wren", "Crane", "Moth", "Dove"), strict=True))


def signatures(ops, bins):
    """Return each bin's starting source after the transfers of whole counts."""
    roots = {name: name for name in NAMES}
    for operation in ops:
        a, *second = operation["bins"]
        if operation["kind"] == "copy":
            roots[a] = roots[second[0]]
        elif operation["kind"] == "swap":
            b = second[0]
            roots[a], roots[b] = roots[b], roots[a]
    return {roots[name] for name in bins}


def values(state, primary, side):
    return state[primary], sum(state[name] for name in side)


def random_program(rng, length):
    start = dict(zip(NAMES, rng.sample(range(32, 91), len(NAMES)), strict=True))
    ops = []
    for kind in rng.choices(KINDS, weights=(4, 3, 3, 2, 2, 1), k=length):
        count, has_amount = OPERATIONS[kind]
        op = {"kind": kind, "bins": rng.sample(NAMES, count)}
        if has_amount:
            op["amount"] = rng.randrange(1, 10)
        ops.append(op)
    return start, ops


def group(index):
    """Make two histories that differ by one middle amount. Track two distinct source counts."""
    rng = random.Random("middle-updates/01/" + str(index))
    size = (12, 18, 24)[index % 3]
    wants_two = bool(index % 2)
    for _ in range(10_000):
        start, ops = random_program(rng, size)
        primary, a, b = rng.sample(NAMES, 3)
        side = (a, b) if wants_two else (a,)
        before = run(start, ops, allow_negative=True)
        answer, first = values(before, primary, side)
        if len(signatures(ops, side)) != len(side) or not 100 <= first < 950 or not 10 <= answer < 950:
            continue
        if len({o["kind"] for o in ops}) < 4:
            continue
        critical = []
        for i in range(size):
            dropped = run(start, ops[:i] + ops[i + 1 :], allow_negative=True)
            if values(dropped, primary, side)[1] != first:
                critical.append(i)
        if len(critical) < 5 or {i * 3 // size for i in critical} != {0, 1, 2}:
            continue
        middle = [i for i in critical if size // 3 <= i < 2 * size // 3 and "amount" in ops[i]]
        if not middle:
            continue
        changed_at = rng.choice(middle)
        changed = ops[changed_at]
        amount = changed["amount"]
        candidates = list(range(1, 10))
        rng.shuffle(candidates)
        for different in candidates:
            if different == amount:
                continue
            alt = ops[:changed_at] + [changed | {"amount": different}] + ops[changed_at + 1 :]
            after = run(start, alt, allow_negative=True)
            other_answer, second = values(after, primary, side)
            if same_format(first, second) and answer == other_answer:
                # Require positive counts throughout both accepted histories.
                try:
                    run(start, ops)
                    run(start, alt)
                except ValueError:
                    continue
                return start, (ops, alt), primary, side, (answer, first, second), changed_at, critical
    raise ValueError("Could not construct a matched history")


def same_format(a, b):
    return 100 <= a < 950 and 100 <= b < 950 and a != b


def render(line, prose):
    kind = line["kind"]
    a, *other = line["bins"]
    b = other[0] if other else ""
    n = line.get("amount", "")
    if not prose:
        return " ".join(str(s) for s in (CODES[kind], a, b, n) if s != "")
    a, b = VENUES[a], VENUES.get(b, "")
    patterns = {
        "add": f"Place {n} new crates at {a}.",
        "remove": f"Remove {n} crates from {a}.",
        "move": f"Depart {a} with {n} crates and deliver them to {b}.",
        "copy": f"Make {a}'s count equal to the current count at {b}.",
        "swap": f"Exchange all crates between {a} and {b}.",
        "double": f"Double the crates at {a}.",
    }
    return patterns[kind]
