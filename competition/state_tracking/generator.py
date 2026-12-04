"""Items that ask for one bin's count after a list of updates, in sets that hold the list's length and its
operations fixed and vary how many of them the answer depends on.

Write a file: python -m competition.state_tracking.generator --split dev --n-sets 20 --out items.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys

from .machine import OPERATIONS, depends_on, run

SPLITS = ("train", "dev", "heldout")
LENGTH = 12  # operations in every list
DEPTHS = (1, 2, 4, 6, 8, 10)  # how many of them the answer depends on, one item of a set each
N_BINS = 4
MAX_TRIES = 20000  # assignments of bins tried for one depth before the set's shapes are drawn again
# Every answer depends on at least one of these, so reading only the lines that name the asked bin does not give it.
ROUTING = ("swap", "copy")
SYSTEM = "You are a helpful assistant."
# Bin names and sentences, one set per split and none shared, so no split is answered by recalling another's text.
POOLS = {
    "train": ["acorn", "bison", "cactus", "delta", "eagle", "fern", "glacier", "harbor", "ivory", "jade", "kiwi", "lagoon"],
    "dev": ["amber", "birch", "cobalt", "dune", "ember", "fjord", "garnet", "heron", "indigo", "juniper", "krill", "lotus"],
    "heldout": ["alder", "brook", "coral", "drift", "elm", "flint", "grove", "hazel", "iris", "jasper", "kelp", "larch"],
}  # fmt: skip
TEMPLATES = {
    "train": {
        "start": "At the start, {counts}.",
        "count": "the {x} bin holds {n} units",
        "add": "Add {n} units to the {x} bin.",
        "remove": "Take {n} units out of the {x} bin.",
        "double": "Double what is in the {x} bin.",
        "move": "Move {n} units from the {x} bin to the {y} bin.",
        "copy": "Set the {x} bin to the same count as the {y} bin.",
        "swap": "Swap the contents of the {x} bin and the {y} bin.",
        "ask": "How many units are in the {x} bin after the last step? Answer with the number alone.",
    },
    "dev": {
        "start": "To begin with, {counts}.",
        "count": "{n} units are in the {x} bin",
        "add": "Put {n} more units into the {x} bin.",
        "remove": "Remove {n} units from the {x} bin.",
        "double": "Make the {x} bin hold twice what it holds now.",
        "move": "Shift {n} units out of the {x} bin and into the {y} bin.",
        "copy": "Change the {x} bin so that its count equals that of the {y} bin.",
        "swap": "Exchange what the {x} bin holds with what the {y} bin holds.",
        "ask": "When every step is done, how many units does the {x} bin hold? Reply with only the number.",
    },
    "heldout": {
        "start": "Initially, {counts}.",
        "count": "the {x} bin contains {n} units",
        "add": "The {x} bin receives {n} units.",
        "remove": "The {x} bin gives up {n} units.",
        "double": "The count in the {x} bin is multiplied by two.",
        "move": "{n} units leave the {x} bin and go to the {y} bin.",
        "copy": "The {x} bin is refilled or drained until it matches the {y} bin.",
        "swap": "The {x} bin and the {y} bin trade their whole contents.",
        "ask": "Once all steps are complete, what is the count in the {x} bin? Give just the number.",
    },
}


def draw_shapes(rng: random.Random) -> list[tuple[str, int | None]]:
    """LENGTH operation kinds, each with its amount where its kind takes one. At most two are doublings."""
    kinds = rng.choices(list(OPERATIONS), weights=[4, 3, 1, 3, 2, 2], k=LENGTH)
    while kinds.count("double") > 2:
        kinds[kinds.index("double")] = "add"
    return [(kind, rng.randrange(2, 10) if OPERATIONS[kind][1] else None) for kind in kinds]


def place(rng: random.Random, shapes: list[tuple[str, int | None]], bins: list[str], pull: float) -> list[dict]:
    """``shapes`` as operations on ``bins``. ``pull`` is the chance that an operation is steered onto the first
    bin, which the question asks about: a high one draws most operations into the answer's dependencies."""
    operations = []
    for kind, amount in shapes:
        named = rng.sample(bins, OPERATIONS[kind][0])
        if rng.random() < pull and bins[0] not in named:
            named[rng.randrange(len(named))] = bins[0]
        operations.append({"kind": kind, "bins": named} | ({} if amount is None else {"amount": amount}))
    return operations


def draw_set(rng: random.Random, bins: list[str]) -> dict[int, dict]:
    """One program per depth of DEPTHS, all with the same start, the same operation kinds and amounts in the same
    order and a two-digit answer, differing only in which bins the operations name. Each answer depends on a swap
    or a copy."""
    while True:
        start = {name: rng.randrange(5, 30) for name in bins}
        shapes = draw_shapes(rng)
        programs = {}
        for depth in DEPTHS:
            for _ in range(MAX_TRIES):
                operations = place(rng, shapes, bins, pull=min(0.95, depth / LENGTH + rng.uniform(-0.15, 0.15)))
                needed = depends_on(operations, bins[0])
                if len(needed) != depth or not any(operations[i]["kind"] in ROUTING for i in needed):
                    continue
                try:
                    answer = run(start, operations)[bins[0]]
                except ValueError:
                    continue
                if 10 <= answer <= 99:
                    programs[depth] = {"start": start, "operations": operations, "answer": answer}
                    break
            else:
                break
        if len(programs) == len(DEPTHS):
            return programs


def render(split: str, program: dict, query: str) -> str:
    """The user's message for ``program``: the starting counts, the numbered steps and the question."""
    say = TEMPLATES[split]
    counts = ", ".join(say["count"].format(x=name, n=count) for name, count in program["start"].items())
    lines = [say["start"].format(counts=counts)]
    for number, operation in enumerate(program["operations"], 1):
        fields = {"x": operation["bins"][0], "n": operation.get("amount")}
        if len(operation["bins"]) == 2:
            fields["y"] = operation["bins"][1]
        lines.append(f"{number}. {say[operation['kind']].format(**fields)}")
    return "\n".join([*lines, "", say["ask"].format(x=query)])


def generate(split: str, n_sets: int, seed: int) -> list[dict]:
    """``n_sets`` sets of ``split``, one item per depth each. An item carries its program, so a reader can check
    the answer with machine.run and the depth with machine.depends_on."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    rng = random.Random(f"{split}:{seed}")
    items = []
    for index in range(n_sets):
        bins = rng.sample(POOLS[split], N_BINS)
        for depth, program in draw_set(rng, bins).items():
            items.append(
                {
                    "item_id": f"{split}-bins-{index:04d}::depth-{depth}",
                    "set_id": f"{split}-bins-{index:04d}",
                    "split": split,
                    "family": "bins",
                    "depth": depth,
                    "length": LENGTH,
                    "query": bins[0],
                    "program": {"start": program["start"], "operations": program["operations"]},
                    "expected": str(program["answer"]),
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": render(split, program, bins[0])},
                    ],
                }
            )
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--n-sets", type=int, default=20, help=f"sets to generate; each makes {len(DEPTHS)} items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    blob = "".join(json.dumps(item, sort_keys=True) + "\n" for item in generate(a.split, a.n_sets, a.seed))
    with open(a.out, "w") as f:
        f.write(blob)
    sys.stdout.write(f"{blob.count(chr(10))} items, sha256 {hashlib.sha256(blob.encode()).hexdigest()}\n")


if __name__ == "__main__":
    main()
