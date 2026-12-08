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


def _case(start, order, third, final, prose, final_first):
    notes = [f"After step 3, {render(third, prose)}.", f"After step 5, {render(final, prose)}."]
    return {
        "history": f"Initially {render(start, False)}. Swap the two named values in order. " + ", ".join(order),
        "note": " ".join(notes[::-1] if final_first else notes),
        "prose": bool(prose),
        "final_first": bool(final_first),
    }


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
            yield {
                "group": a + b + c + d,
                **_case(start, orders[actual], third[proposed], final[0], prose, final_first),
                "consistent": actual == proposed,
            }


def single_bin_control():
    """Six possible halfway states. Each has four neighbors that change exactly two bins."""
    start = {"A": 11, "B": 11, "C": 22, "D": 22}
    orders = [
        "AC CD AD BD AB",
        "AC BD AD AB CD",
        "AC AB CD BD AD",
        "BD AB CD AC AD",
        "AC BD BC AB AB",
        "AC AB AD BD CD",
    ]
    paths = [history(order.split()) for order in orders]
    states = [run(start, path[:3]) for path in paths]
    final = run(start, paths[0])
    if len({tuple(s.values()) for s in states}) != 6 or any(run(start, path) != final for path in paths):
        raise ValueError("Expected six different intermediate states and one ending")
    for i, j, prose, final_first in product(range(6), range(6), range(2), range(2)):
        if sum(states[i][k] != states[j][k] for k in start) in (0, 2):
            yield {
                **_case(start, orders[i].split(), states[j], final, prose, final_first),
                "consistent": i == j,
                "weight": 4 if i == j else 1,
            }


if __name__ == "__main__":
    for row in controls():
        sys.stdout.write(json.dumps(row) + "\n")
