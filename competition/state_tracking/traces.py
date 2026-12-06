"""Write the reasoning of a bin item as a compact scratchpad: after every k-th step, one line naming the bins
whose counts changed and what they hold. The interpreter writes it, so every line is right. Supervised rows built
from it teach a model to write its state less often than at each step.

Run: python -m competition.state_tracking.traces --items items.jsonl --every 1 2 --out rows.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys

from .evaluate import REASONING_EFFORT
from .machine import run
from .pool import split_by_set
from .readout import load


def scripted_trace(item: dict, every: int) -> str:
    """The scratchpad of ``item`` written at every ``every``-th step and at the last one: a line holds the step's
    number and each bin whose count differs from the last line written, or "same" when none does. It closes on
    the asked bin and its count. Raises unless ``every`` is at least 1."""
    if every < 1:
        raise ValueError(f"a line is written every 1 or more steps, not every {every}")
    start, operations = item["program"]["start"], item["program"]["operations"]
    written = dict(start)
    lines = []
    for step in range(1, len(operations) + 1):
        if step % every and step != len(operations):
            continue
        state = run(start, operations[:step])
        changed = [f"{name} {count}" for name, count in state.items() if count != written[name]]
        lines.append(f"{step}: {', '.join(changed) if changed else 'same'}")
        written = state
    return "\n".join([*lines, f"{item['query']} {written[item['query']]}."])


def scripted_rows(items: list[dict], every: list[int], seed: int) -> list[dict]:
    """One supervised conversation per item: its prompt, then a model turn whose reasoning is the scratchpad at a
    spacing drawn from ``every`` by ``seed`` and whose text is the answer. Each row names its spacing."""
    rng = random.Random(seed)
    rows = []
    for item in items:
        spacing = rng.choice(every)
        turn = {"role": "assistant", "reasoning_content": scripted_trace(item, spacing), "content": item["expected"]}
        rows.append(
            {
                "messages": [*item["messages"], turn],
                "reasoning_effort": REASONING_EFFORT,
                "item_id": item["item_id"],
                "every": spacing,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--every", type=int, nargs="+", required=True, help="spacings to draw from, one per row")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--validation-sets", type=int, default=0, help="how many of the last sets go to OUT.validation")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = load(a.items)
    train, validation = split_by_set(items, scripted_rows(items, a.every, a.seed), a.validation_sets)
    files = {a.out: train} | ({f"{a.out}.validation": validation} if a.validation_sets else {})
    for path, part in files.items():
        with open(path, "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in part)
        sys.stdout.write(f"{len(part)} rows -> {path}\n")


if __name__ == "__main__":
    main()
