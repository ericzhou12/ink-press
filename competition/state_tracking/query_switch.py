"""Generate fresh crossed query and initial-position controls for Inkling."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from . import generator, machine, weight_roster

DEPTHS = (2, 4, 6)
SHARDS = 6
SEED = "query-switch-dec11-v1"


def signature(ops, target):
    steps = machine.depends_on(ops, target)
    return len(steps), sum(ops[i]["kind"] in generator.ROUTING for i in steps)


def draw(rng, depth):
    """Draw two different targets that require equally many routed and arithmetic operations."""
    for _ in range(100000):
        names = rng.sample(generator.POOLS["dev"], 4)
        start = dict(zip(names, rng.sample(range(5, 30), 4), strict=True))
        shapes = generator.draw_shapes(rng, 12)
        if not any(kind in generator.ROUTING for kind, _ in shapes):
            continue
        ops = generator.place(rng, shapes, names, depth)
        try:
            end = machine.run(start, ops)
        except ValueError:
            continue
        a = names[0]
        sig = signature(ops, a)
        if len(set(end.values())) < 4 or not 0 < sig[1] < depth:
            continue
        possible = [
            b
            for b in names[1:]
            if signature(ops, b) == sig
            and machine.depends_on(ops, b) != machine.depends_on(ops, a)
            and all(10 <= end[x] <= 99 and start[x] != end[x] for x in (a, b))
        ]
        if possible:
            a, b = rng.sample([a, rng.choice(possible)], 2)
            return start, ops, end, a, b
    raise RuntimeError("Could not draw a matched program")


def build():
    rows = []
    for shard in range(SHARDS):
        for i, depth in enumerate(DEPTHS):
            block = shard * len(DEPTHS) + i
            rng = random.Random(f"{SEED}/{block}")
            start, ops, end, a, b = draw(rng, depth)
            slot = 1 + (shard + i) % 3
            names = [n for n in start if n not in (a, b)]
            rng.shuffle(names)
            names.insert(0, a)
            names.insert(slot, b)
            for order in (0, 1):
                program = {"start": {name: start[name] for name in names}, "operations": ops}
                for target, other in ((a, b), (b, a)):
                    text = generator.render("dev", program, target)
                    rows.append(
                        {
                            "block": block,
                            "shard": shard,
                            "order": order,
                            "depth": depth,
                            "position": names.index(target) + 1,
                            "query": target,
                            "program": program,
                            "expected": str(end[target]),
                            "alternate": str(end[other]),
                            "item_id": hashlib.sha256(text.encode()).hexdigest()[:24],
                            "messages": [
                                {"role": "system", "content": generator.SYSTEM},
                                {"role": "user", "content": text},
                            ],
                        }
                    )
                names[0], names[slot] = names[slot], names[0]
    return sorted(rows, key=lambda x: x["item_id"])


def panels():
    rows = build()
    if len({r["item_id"] for r in rows}) != SHARDS * 12:
        raise ValueError("Repeated or missing prompts")
    # Changing the opening order duplicates the program for each target by design.
    weight_roster.check([r for r in rows if not r["order"]])
    return [weight_roster.project([r for r in rows if r["shard"] == i]) for i in range(SHARDS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = panels()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for i, blob in enumerate(data):
        (args.out / f"{i}.jsonl").write_bytes(blob)
    sys.stdout.write(json.dumps([hashlib.sha256(b).hexdigest() for b in data], indent=2) + "\n")


if __name__ == "__main__":
    main()
