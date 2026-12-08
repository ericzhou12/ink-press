"""Offline prototype only. Cross histories and intermediate reports with an identical final state."""

import json
import sys
from itertools import permutations, product

from .machine import run


def history(order):
    return [{"kind": "swap", "bins": list(pair)} for pair in order]


def render(state, prose):
    if prose:
        return ", ".join(f"{k} held {v}" for k, v in state.items())
    return ", ".join(f"{k}={v}" for k, v in state.items())


def controls():
    start = dict(zip("ABCD", (11, 22, 37, 48), strict=True))
    for a, b, c, d in permutations(start):
        middle = [a + b, a + c, b + c]
        orders = [[a + d, *steps, b + d] for steps in (middle, middle[::-1])]
        third = [run(start, history(order[:3])) for order in orders]
        final = [run(start, history(order)) for order in orders]
        if third[0] == third[1] or final[0] != final[1]:
            raise ValueError("Expected different intermediate states and equal final states")
        for actual, proposed, prose, final_first in product(range(2), repeat=4):
            notes = [f"After step 3, {render(third[proposed], prose)}.", f"After step 5, {render(final[0], prose)}."]
            yield {
                "group": a + b + c + d,
                "history": f"Initially {render(start, False)}. Swap the two named values in order. "
                + ", ".join(orders[actual]),
                "note": " ".join(notes[::-1] if final_first else notes),
                "prose": bool(prose),
                "final_first": bool(final_first),
                "consistent": actual == proposed,
            }


if __name__ == "__main__":
    for row in controls():
        sys.stdout.write(json.dumps(row) + "\n")
