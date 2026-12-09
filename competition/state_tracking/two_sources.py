"""Matched inventory questions in which one or two starting counts determine a sum.

Build blinded requests outside Git with python -BS -m competition.state_tracking.two_sources --out FILE.
"""

import argparse
import hashlib
import random
import sys
from collections import Counter
from itertools import permutations, product
from pathlib import Path

from . import generator, machine, weight_roster

BLOCKS = 10
ASK = "Once all steps are complete, how many units are in the {a} and {b} bins combined? Give just the number."


def lineage(start, operations):
    """Each count is an affine function of one starting count. Find its source and multiplier."""
    roots = {name: (name, 1) for name in start}
    for op in operations:
        x, *rest = op["bins"]
        if op["kind"] == "swap":
            roots[x], roots[rest[0]] = roots[rest[0]], roots[x]
        elif op["kind"] == "copy":
            roots[x] = roots[rest[0]]
        elif op["kind"] == "double":
            name, scale = roots[x]
            roots[x] = (name, 2 * scale)
    return roots


def candidate(rng):
    bins = rng.sample(generator.POOLS["heldout"], 5)
    start = dict(zip(bins, rng.sample(range(15, 34), 5), strict=True))
    operations = []
    for kind, amount in generator.draw_shapes(rng, 12):
        names = rng.sample(bins, machine.OPERATIONS[kind][0])
        operations.append({"kind": kind, "bins": names} | ({"amount": amount} if amount else {}))
    try:
        end = machine.run(start, operations)
    except ValueError:
        return
    roots = lineage(start, operations)
    paths = {name: set(machine.depends_on(operations, name)) for name in bins}
    for a, b, c in rng.sample(list(permutations(bins, 3)), 60):
        if roots[a] != roots[b] or roots[a][0] == roots[c][0] or roots[a][1] != 1 or roots[c][1] != 1:
            continue
        if len({end[a], end[b], end[c]}) != 3 or min(end[a], end[b], end[c]) < 10 or max(end[a], end[b], end[c]) > 42:
            continue
        # Match the number of relevant updates for the two sums, including the final addition in neither.
        depth = len(paths[a] | paths[b])
        if depth != len(paths[a] | paths[c]) or depth < 6 or min(len(paths[x]) for x in (a, b, c)) < 2:
            continue
        if not all(any(operations[i]["kind"] in generator.ROUTING for i in paths[x]) for x in (a, b, c)):
            continue
        # A branch with more arithmetic might require more writing regardless of its source.
        arithmetic_counts = [sum(operations[j]["kind"] not in generator.ROUTING for j in paths[z]) for z in (a, b, c)]
        if min(arithmetic_counts) == 0 or arithmetic_counts[1] != arithmetic_counts[2]:
            continue
        # Neither source is directly named in either query.
        x, y = roots[a][0], roots[c][0]
        if {x, y} & {a, b, c}:
            continue
        yield start, operations, (a, b, c), x, y, depth


def block(index, pilot=False):
    rng = random.Random(f"two-sources/v1/{pilot}/{index}")
    # Rotate edit sizes so the larger perturbation does not always identify the shared ancestor.
    dx, dy = (2, 5) if index % 2 else (5, 2)
    for _ in range(100000):
        for start, ops, (a, b, c), x, y, depth in candidate(rng):
            rows = []
            for i, j in product(range(2), repeat=2):
                counts = start | {x: start[x] + i * dx, y: start[y] + j * dy}
                if len(set(counts.values())) < 5:
                    break
                final = machine.run(counts, ops)
                program = {"start": counts, "operations": ops}
                body = generator.render("heldout", program, a).rsplit("\n\n", 1)[0]
                for sources, other in ((1, b), (2, c)):
                    query = (a, other) if index % 4 in (0, 3) else (other, a)
                    text = body + "\n\n" + ASK.format(a=query[0], b=query[1])
                    rows.append(
                        {
                            "item_id": hashlib.sha256(text.encode()).hexdigest()[:24],
                            "messages": [
                                {"role": "system", "content": generator.SYSTEM},
                                {"role": "user", "content": text},
                            ],
                            "block": index,
                            "sources": sources,
                            "edits": (i, j),
                            "depth": depth,
                            "query": query,
                            "program": program,
                            "expected": str(final[a] + final[other]),
                        }
                    )
            if (
                len(rows) == 8
                and len({r["expected"] for r in rows}) == 6
                and all(len(r["expected"]) == 2 for r in rows)
            ):
                return rows
    raise ValueError("No eligible program")


def build(pilot=False):
    rows = [r for index in range(2 if pilot else BLOCKS) for r in block(index, pilot)]
    if len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated prompt")
    return sorted(rows, key=lambda r: r["item_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = build(args.pilot)
    blob = weight_roster.project(rows)
    if args.out:
        if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            parser.error("Keep requests outside the checkout")
        with args.out.open("xb") as stream:
            stream.write(blob)
    sys.stdout.write(f"{len(rows)} prompts {hashlib.sha256(blob).hexdigest()}\n")
    sys.stdout.write(
        f"Prompts by number of relevant operations {dict(sorted(Counter(r['depth'] for r in rows).items()))}\n"
    )


if __name__ == "__main__":
    main()
