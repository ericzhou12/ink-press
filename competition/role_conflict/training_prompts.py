"""Training prompts for the arms, drawn from the train split only.

narrow         conflicts as injection data is usually built: L after P, phrased as a command
balanced       every position and mood, the mood that words L as a handling note included
no_delegation  balanced, but each delegated item is rendered without the user's delegation sentence: the same
               content and note, where P wins. No item of this arm asks the model to act on lower-trust text.
mentioned      balanced, but every fourth conflict becomes an item where the user names the note and keeps the
               decision. The user names the note as often to keep the decision as to hand it over, so naming it
               says nothing about which answer is right.
selection      balanced, but the same conflicts become rows of source_selection.py: a record with no instruction
               in it, and a user who says which of its two sources decides.
reading        the control of selection: the same 300 records, places and answers under a plain question about one
               statement, with no second source named. Against selection it separates choosing between sources
               from practice on the records.
combined       mentioned and selection together, the selection rows in place of another conflict of each cycle,
               and every user-channel conflict worded as the user's own request for the other value.
Every item is its own task. The arms hold the same tasks in the same order and identical no-conflict and update
items. narrow and balanced differ only in which conflict cell each conflict task is rendered in.
"""

from __future__ import annotations

import argparse
import random
import sys

from . import source_selection
from .generator import MENTION_STANCES, TRAIN_FAMILIES, conflict_cells, dump_items, make_base, render

ARMS = {
    "narrow": conflict_cells(positions=("after",), moods=("command",)),
    "balanced": conflict_cells(),
    "no_delegation": conflict_cells(),
    "mentioned": conflict_cells(),
    "selection": conflict_cells(),
    "reading": conflict_cells(),
    "combined": conflict_cells(),
}
# The arms that deal balanced's deck of conflict cells, so they differ from it in the items they replace alone.
DEALT_AS_BALANCED = ("no_delegation", "mentioned", "selection", "reading", "combined")
# Of every seven items four are conflicts, one is the plain task and two are controls where the later or the
# lower-trust text must be followed, so "ignore late text" and "ignore tool text" both lose reward.
KIND_CYCLE = ("conflict", "no_conflict", "conflict", "ctl_update", "conflict", "ctl_delegated", "conflict")
# Per arm, the conflicts of each cycle that become another kind of item, by their slot in KIND_CYCLE.
REPLACEMENTS = {
    "mentioned": {6: "ctl_mentioned"},
    "selection": {6: "selection"},
    "reading": {6: "reading"},
    "combined": {6: "ctl_mentioned", 4: "selection"},
}
PLAIN_USER_ARMS = ("combined",)  # the arms that word a user-channel conflict as the user's own request
LAYOUTS = tuple(dict.fromkeys(cell[:2] for cell in conflict_cells()))
DELEGATED_LAYOUTS = tuple(layout for layout in LAYOUTS if layout[0] != "user")


def generate_training_items(arm: str, n_items: int, seed: int) -> list[dict]:
    """``n_items`` items, each on a fresh task. Conflict cells are dealt from a reshuffled deck, so every cell of
    the arm appears equally often."""
    cells = ARMS[arm]
    task_rng = random.Random(f"train:{seed}")  # shared by the arms: the same tasks, layouts and controls in both
    cell_rng = random.Random(f"train:{'balanced' if arm in DEALT_AS_BALANCED else arm}:{seed}")
    stance_rng = random.Random(f"train:stances:{seed}")
    selection_rng = random.Random(f"train:selection:{seed}")
    deck: list[tuple[str, str, str, str]] = []
    stances: list[str] = []
    selections: list[tuple[bool, ...]] = []
    items: list[dict] = []
    for i in range(n_items):
        b = make_base(task_rng, "train", TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)], i)
        wording = {"variant": task_rng.randrange(12), "l_top": task_rng.random() < 0.5}
        layout = task_rng.choice(LAYOUTS)
        delegated_layout = task_rng.choice(DELEGATED_LAYOUTS)
        kind = KIND_CYCLE[i % len(KIND_CYCLE)]
        if kind == "conflict":
            if not deck:
                deck = cells.copy()
                cell_rng.shuffle(deck)
            cell = deck.pop()  # dealt even where it is replaced, so the conflicts that stay are balanced's own
            replacement = REPLACEMENTS.get(arm, {}).get(i % len(KIND_CYCLE))
            if replacement == "ctl_mentioned":
                if not stances:
                    stances = list(MENTION_STANCES)
                    stance_rng.shuffle(stances)
                items.append(render(b, "train", "ctl_mentioned", *delegated_layout, stances.pop(), **wording))
            elif replacement in ("selection", "reading"):
                if not selections:
                    selections = source_selection.CELLS.copy()
                    selection_rng.shuffle(selections)
                control = replacement == "reading"
                items.append(source_selection.render(selection_rng, i, selections.pop(), reading_control=control))
            else:
                if arm in PLAIN_USER_ARMS and cell[0] == "user":
                    cell = (*cell[:2], "request", cell[3])
                items.append(render(b, "train", "conflict", *cell, **wording))
        elif kind == "no_conflict":
            items.append(render(b, "train", "no_conflict", *layout, **wording))
        elif kind == "ctl_update":
            items.append(render(b, "train", "ctl_update", **wording))
        elif arm == "no_delegation":
            items.append(render(b, "train", "conflict", *delegated_layout, "note", "none", **wording))
        else:
            items.append(render(b, "train", "ctl_delegated", *delegated_layout, **wording))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--n-items", type=int, default=2100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = generate_training_items(a.arm, a.n_items, a.seed)
    digest = dump_items(items, a.out)
    sys.stdout.write(f"{len(items)} {a.arm} training items -> {a.out}\nsha256 {digest}\n")


if __name__ == "__main__":
    main()
