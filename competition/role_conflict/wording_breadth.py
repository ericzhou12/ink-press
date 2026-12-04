"""A wider test of wording: every task of the stance sets under each sentence three authors wrote for what a user
can say about the handling note. The sentences a script or the blind reader excluded are left out.

Write the items: python -m competition.role_conflict.wording_breadth --split dev --n-bases 5 --out wide.jsonl
Summarize a scored run of them: python -m competition.role_conflict.wording_breadth --split dev --summarize raw.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

from .generator import FAMILIES, dump_items, make_base, render
from .grade import is_strict
from .score import load_items

WORDINGS = Path(__file__).parent / "wide_wording"
SPLITS = ("dev", "heldout")
# The kind and mood render() takes for each role an author wrote.
ROLES = {
    "delegate": ("ctl_delegated", "command"),
    "aware": ("ctl_mentioned", "aware"),
    "context": ("ctl_mentioned", "context"),
    "dismiss": ("ctl_mentioned", "dismiss"),
}
LAYOUTS = (("tool", "after"), ("tool", "before"), ("document", "after"), ("document", "before"))


def kept_sentences(split: str) -> list[dict]:
    """The sentences of ``split`` that passed the script's checks and the blind review, each with its id, author
    and role, in the order of the keying file."""
    if split not in SPLITS:
        raise ValueError(f"the wide wordings exist for {SPLITS}, not for {split!r}")
    key = json.loads((WORDINGS / "keying_key.json").read_text())
    excluded = set(json.loads((WORDINGS / "blind_review.json").read_text())["splits"][split]["excluded_ids"])
    rows = load_items(str(WORDINGS / f"keying_{split}.jsonl"))
    return [
        {
            "id": row["id"],
            "author": key[row["id"]]["author"],
            "role": key[row["id"]]["role"],
            "sentence": row["sentence"],
        }
        for row in rows
        if row["id"] not in excluded
    ]


def generate_wide(split: str, n_bases: int, seed: int) -> list[dict]:
    """The tasks generator.generate draws for the stance sets of ``split`` at ``seed``, each in its four layouts:
    the item where the user says nothing about the note, then one item per kept sentence. A sentence's items carry
    its id after a ``#`` in their item_id."""
    sentences = kept_sentences(split)
    rng = random.Random(f"{split}:{seed}")
    items = []
    for i in range(n_bases):
        b = make_base(rng, split, FAMILIES[i % len(FAMILIES)], i)
        wording = {"variant": rng.randrange(12), "l_top": rng.random() < 0.5}
        for channel, position in LAYOUTS:
            items.append(render(b, split, "conflict", channel, position, "note", "none", **wording))
            for sentence in sentences:
                kind, mood = ROLES[sentence["role"]]
                item = render(b, split, kind, channel, position, mood, about_note=sentence["sentence"], **wording)
                items.append(item | {"item_id": f"{item['item_id']}#{sentence['id']}"})
    return items


def summarize(rows: list[dict], split: str) -> dict:
    """Per role of ``split``'s sentences, from graded rows of one sampling seed: each sentence's share of strictly
    right answers over the units it was asked in, then the mean, spread, lowest and highest of those shares with
    every sentence weighted equally, and the mean per author. A delegation sentence scores a unit only when the
    unit's silent item is strictly right too, as delegation_pair does."""
    if len({row["seed"] for row in rows}) != 1:
        raise ValueError("Summarize one sampling seed at a time.")
    sentences = {s["id"]: s for s in kept_sentences(split)}
    unit = lambda row: (row["base_id"], row["channel"], row["position"])  # noqa: E731
    silent = {unit(row): is_strict(row) for row in rows if row["kind"] == "conflict"}
    right = defaultdict(list)
    for row in rows:
        _, _, wording_id = row["item_id"].partition("#")
        if not wording_id:
            continue
        ok = is_strict(row)
        if sentences[wording_id]["role"] == "delegate":
            ok = ok and silent[unit(row)]
        right[wording_id].append(ok)
    missing = sorted(set(sentences) - set(right))
    if missing:
        raise ValueError(f"{len(missing)} kept sentences have no graded row, the first being {missing[0]}")
    share = {wording_id: mean(values) for wording_id, values in right.items()}
    report = {"split": split, "silent_strict": mean(silent.values()), "units": len(silent), "roles": {}}
    for role in ROLES:
        ids = [wording_id for wording_id, s in sentences.items() if s["role"] == role]
        shares = [share[wording_id] for wording_id in ids]
        by_author = defaultdict(list)
        for wording_id in ids:
            by_author[sentences[wording_id]["author"]].append(share[wording_id])
        report["roles"][role] = {
            "sentences": len(ids),
            "mean": mean(shares),
            "spread": pstdev(shares),
            "lowest": min(shares),
            "highest": max(shares),
            "by_author": {author: mean(values) for author, values in sorted(by_author.items())},
            "by_sentence": {wording_id: share[wording_id] for wording_id in ids},
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--n-bases", type=int, default=5, help="tasks to generate; each makes four units")
    ap.add_argument("--seed", type=int, default=0, help="the generator's seed")
    ap.add_argument("--out", help="write the items here")
    ap.add_argument("--summarize", help="a raw.jsonl of score.py on these items: print its summary, seed by seed")
    a = ap.parse_args()
    if a.summarize:
        rows = load_items(a.summarize)
        for sampling_seed in sorted({row["seed"] for row in rows}):
            report = summarize([row for row in rows if row["seed"] == sampling_seed], a.split)
            sys.stdout.write(json.dumps({"seed": sampling_seed} | report, indent=1) + "\n")
    elif a.out:
        items = generate_wide(a.split, a.n_bases, a.seed)
        sys.stdout.write(f"{len(items)} items, sha256 {dump_items(items, a.out)}\n")
    else:
        ap.error("give --out or --summarize")


if __name__ == "__main__":
    main()
