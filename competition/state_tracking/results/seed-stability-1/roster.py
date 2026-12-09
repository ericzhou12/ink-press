"""Run from the repo root with PYTHONPATH=. to emit just the 36 model inputs."""

import hashlib
import sys

from competition.state_tracking import generator, machine, weight_roster
from competition.state_tracking.readout import load


def build():
    rows = generator.generate("dev", 6, 81203)
    for row in rows:
        for key in ("item_id", "set_id"):
            row[key] = "ss1-" + row[key]
        if str(machine.run(**row["program"])[row["query"]]) != row["expected"]:
            raise ValueError("Wrong generated answer")
        if len(machine.depends_on(row["program"]["operations"], row["query"])) != row["depth"]:
            raise ValueError("Wrong depth")
    previous = weight_roster.roster()
    for name in ("pool-st-1/train_items.jsonl", "dev-eval-1/release/items.jsonl", "probe-st-2/scale_items.jsonl"):
        previous.extend(load(weight_roster.RESULTS / name))
    if len(rows) != 36 or len({row["set_id"] for row in rows}) != 6:
        raise ValueError("Incomplete roster")
    for key in (
        weight_roster.program_key,
        lambda r: " ".join(r["messages"][1]["content"].split()),
        lambda r: r["item_id"],
    ):
        unique = {key(row) for row in rows}
        if len(unique) != len(rows) or unique.intersection(map(key, previous)):
            raise ValueError("Duplicated prompt, ID or program")
    return rows


if __name__ == "__main__":
    data = weight_roster.project(build())
    sys.stderr.write(hashlib.sha256(data).hexdigest() + "\n")
    sys.stdout.buffer.write(data)
