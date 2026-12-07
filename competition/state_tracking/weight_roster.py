"""Build the fresh WEIGHT-EDIT-1 development roster and check for duplicated programs."""

import hashlib
import json
import sys
from pathlib import Path

from . import generator, machine
from .readout import load

RESULTS = Path(__file__).parent / "results"
STUDY = RESULTS / "weight-edit-1"


def program_key(row):
    """Rename bins in order of first use, starting with the queried bin."""
    start, ops = row["program"]["start"], row["program"]["operations"]
    ids = {row["query"]: 0}
    steps = []
    for op in ops:
        bins = tuple(ids.setdefault(name, len(ids)) for name in op["bins"])
        steps.append((op["kind"], bins, op.get("amount")))
    initial = tuple(start[name] for name in ids)
    unused = tuple(sorted(start[name] for name in start.keys() - ids.keys()))
    return initial, unused, tuple(steps)


def roster():
    items = generator.generate("dev", 6, 71001)
    for row in items:
        for key in ("item_id", "set_id"):
            row[key] = "we1-" + row[key]
        if str(machine.run(**row["program"])[row["query"]]) != row["expected"]:
            raise ValueError("Incorrect generated answer")
    return items


def encode(rows):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()


def project(items):
    return encode([{"item_id": r["item_id"], "messages": r["messages"]} for r in items])


def check(items):
    files = ("pool-st-1/train_items.jsonl", "dev-eval-1/release/items.jsonl")
    references = {}
    prior = []
    for name in files:
        path = RESULTS / name
        rows = load(path)
        references[name] = {"rows": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        prior.extend(rows)
    if len(items) != 36 or len(prior) != 360:
        raise ValueError("Unexpected roster size")
    for key in (program_key, lambda r: " ".join(r["messages"][1]["content"].split()), lambda r: r["item_id"]):
        values = {key(r) for r in items}
        if len(values) != len(items) or values.intersection(map(key, prior)):
            raise ValueError("Repeated program, prompt or identifier")
    return {
        "item_seed": 71001,
        "count": len(items),
        "references": references,
        "items_sha256": hashlib.sha256(encode(items)).hexdigest(),
        "inputs_sha256": hashlib.sha256(project(items)).hexdigest(),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(check(roster()), indent=2) + "\n")
