"""Count matched A::B programs without selecting a roster or reading model replies.

The four rules come from Reasoning Gym 0.1.25, as printed in gym-probe-1.
Run with python -m competition.state_tracking.rewrite_depth.
"""

import json
import sys
from collections import Counter, defaultdict
from itertools import product

SYMBOLS = ("A#", "B#", "#A", "#B")


def parallel(program):
    """Apply every eligible pair in the current row before examining any new neighbors."""
    waves = []
    while True:
        row = []
        swaps = deletions = i = 0
        while i < len(program):
            a = program[i]
            if i + 1 == len(program) or a[1] != "#" or program[i + 1][0] != "#":
                row.append(a)
                i += 1
                continue
            b = program[i + 1]
            if a[0] == b[1]:
                deletions += 1
            else:
                row.extend((b, a))
                swaps += 1
            i += 2
        if not swaps + deletions:
            return tuple(row), waves
        waves.append((swaps, deletions))
        program = row


def linear(program):
    """Each incoming #X cancels the last unmatched X#, passing all other letters."""
    pending = {"A": [], "B": []}
    left = []
    right_count = inversions = peak = 0
    for i, symbol in enumerate(program):
        if symbol[0] == "#":
            inversions += right_count
            stack = pending[symbol[1]]
            if stack:
                stack.pop()
            else:
                left.append(symbol)
        else:
            pending[symbol[0]].append(i)
            right_count += 1
            peak = max(peak, len(pending["A"]) + len(pending["B"]))
    survivors = set(pending["A"] + pending["B"])
    return tuple(left + [s for i, s in enumerate(program) if i in survivors]), inversions, peak


def capacity(groups):
    """Maximum disjoint pairs, both unrestricted and requiring unlike answers."""
    total = different = 0
    for shallow, deep in groups.values():
        a, b = shallow.total(), deep.total()
        if not a or not b:
            continue
        total += min(a, b)
        # A single answer class can only pair with its complement. Any two classes reach the whole other side.
        largest = max((shallow + deep).values())
        different += min(a, b, a + b - largest)
    return {"pairs": total, "different_answers": different}


def audit(length):
    if length not in (7, 8, 9):
        raise ValueError("use length 7, 8 or 9")
    groups = defaultdict(lambda: (Counter(), Counter()))
    matched = defaultdict(lambda: (Counter(), Counter()))
    for program in product(SYMBOLS, repeat=length):
        answer, waves = parallel(program)
        shortcut, inversions, peak = linear(program)
        if answer != shortcut:
            raise ValueError(f"solvers disagree on {program}")
        moves = sum(a + b for a, b in waves)
        if not answer or moves < 4:
            continue
        depth = len(waves)
        key = (tuple(sorted(program)), moves, len(answer))
        if length < 9:
            if depth == 3:
                continue
            side = int(depth >= 4)
            extra = waves[0]
        else:
            if depth < 3 or depth == 4 or len(answer) < 3 or len(set(answer)) < 2:
                continue
            side = int(depth >= 5)
            key += (waves[0], inversions)
            extra = peak
        groups[key][side][answer] += 1
        matched[key, extra][side][answer] += 1
    return {"checked": len(SYMBOLS) ** length, "base": capacity(groups), "stricter": capacity(matched)}


if __name__ == "__main__":
    json.dump({n: audit(n) for n in (7, 8, 9)}, sys.stdout, indent=2)
    sys.stdout.write("\n")
