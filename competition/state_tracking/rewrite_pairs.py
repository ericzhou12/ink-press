"""Prepare the answer-free A::B pilot. The collector needs only the JSONL emitted on stdout."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from .rewrite_depth import SYMBOLS, linear, parallel

RESULTS = Path(__file__).parent / "results"
PROMPT = """Rewrite the following sequence until no rule applies. In each round, apply all currently
eligible adjacent pairs simultaneously. Wait until the next round to rewrite newly adjacent pairs.
A# #A and B# #B each disappear. A# #B becomes #B A#. B# #A becomes #A B#.
Return only the remaining symbols in order, separated by spaces.

Sequence: """


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def orbit(x):
    """Renaming A and B or reflecting the row and flipping all symbols preserves the rules."""
    mirror = tuple(s[::-1] for s in reversed(x))
    swap = str.maketrans("AB", "BA")
    return (x, mirror, tuple(s.translate(swap) for s in x), tuple(s.translate(swap) for s in mirror))


def copy_flags(x, answer):
    seq = iter(x)
    if all(s in seq for s in answer):
        return None
    count = len(x) - len(answer)
    blocks = (x[:i] + x[i + count :] for i in range(len(answer) + 1))
    sortable = any(tuple(sorted(z, key=lambda s: s[0] != "#")) == answer for z in blocks)
    return sortable, (x[0], x[-1]) == (answer[0], answer[-1])


def prior_programs():
    """The earlier ten-symbol probe is the only matching length. Exclude its one-symbol neighborhood."""
    banned = set()
    path = RESULTS / "gym-probe-1" / "items.jsonl"
    programs = [
        tuple(row["messages"][-1]["content"].split("following program:")[1].strip().splitlines()[0].split())
        for row in map(json.loads, path.read_text().splitlines())
        if row["task"] == "ab"
    ]
    if len(programs) != 6 or any(len(x) != 10 for x in programs):
        raise ValueError("Unexpected earlier A::B probe")
    for program in programs:
        for x in orbit(program):
            for i, symbol in product(range(10), SYMBOLS):
                banned.add(x[:i] + (symbol,) + x[i + 1 :])
    return banned


def candidates():
    banned = prior_programs()
    groups = defaultdict(lambda: ([], []))
    for x in product(SYMBOLS, repeat=10):
        answer, waves = parallel(x)
        if len(waves) not in (3, 5) or len(answer) not in (6, 8) or x in banned:
            continue
        moves = sum(sum(w) for w in waves)
        if moves < 4 or len(set(answer)) < 2:
            continue
        flags = copy_flags(x, answer)
        if flags is None:
            continue
        independent, inversions, peak = linear(x)
        if independent != answer:
            raise ValueError("A::B solvers disagree")
        key = (tuple(sorted(x)), moves, len(answer), waves[0], inversions, peak, flags)
        groups[key][int(len(waves) == 5)].append((x, answer))
    for shallow, deep in groups.values():
        for (x, y), (u, v) in product(shallow, deep):
            if y != v:
                yield x, u


def priority(pair, stage):
    a, b = pair
    same_counts = sorted(linear(a)[0]) == sorted(linear(b)[0])
    return not same_counts, digest([stage, pair])


def representatives(edges):
    """One candidate per connected component of the graph of symmetry classes."""
    neighbors = defaultdict(set)
    incident = defaultdict(list)
    for edge in edges:
        a, b = (min(orbit(x)) for x in edge)
        neighbors[a].add(b)
        neighbors[b].add(a)
        incident[a].append(edge)
    unseen = set(neighbors)
    while unseen:
        queue = [unseen.pop()]
        choices = []
        while queue:
            node = queue.pop()
            choices.extend(incident[node])
            new = neighbors[node] & unseen
            unseen -= new
            queue.extend(new)
        yield min(choices, key=lambda edge: priority(edge, "edge"))


def projection():
    edges = list(candidates())
    components = defaultdict(list)
    for pair in representatives(edges):
        components[len(linear(pair[0])[0])].append(pair)
    if len(edges) != 204 or {k: len(v) for k, v in components.items()} != {6: 21, 8: 15}:
        raise ValueError("Unexpected candidate or component counts")
    records = []
    commitments = []
    for size in (6, 8):
        selected = sorted(components[size], key=lambda p: priority(p, "pair"))[:12]
        if sum(not priority(pair, "pair")[0] for pair in selected) != 7:
            raise ValueError("Changed number of pairs matched on answer composition")
        for pair in selected:
            for x in pair:
                uid = digest(["item", x])
                records.append({"item_id": uid, "messages": [{"role": "user", "content": PROMPT + " ".join(x)}]})
                answer, waves = parallel(x)
                commitments.append((uid, digest(pair), len(waves), answer))
    if len({r["item_id"] for r in records}) != 48 or Counter(c[2] for c in commitments) != {3: 24, 5: 24}:
        raise ValueError("Incomplete or duplicate selection")
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r["item_id"]))
    return raw.encode(), digest(sorted(commitments))


if __name__ == "__main__":
    data, commitment = projection()
    sys.stdout.buffer.write(data)
    sys.stderr.write(f"Inputs {hashlib.sha256(data).hexdigest()}\nPair and answer commitment {commitment}\n")
