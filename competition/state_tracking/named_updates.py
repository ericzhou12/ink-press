"""Read explicit pairs of bin assignments before comparing them with simulated updates.

Exploratory description of archived development text. No final answers are graded.
Run python -BS -m competition.state_tracking.named_updates from the checkout root.
"""

import json
import re
import sys
from collections import Counter
from hashlib import sha256

from . import seed_recount, seed_stability_audit
from .machine import depends_on, run
from .paired_readout import SEEDS, index_rows, verify_files
from .rank_text import ROOT, layout
from .readout import load
from .request_time import layouts

PAIR = re.compile(
    r"(?:^|:|[=-]>|\.)[ \t]*([A-Za-z]+)([ \t]*=[ \t]*|[ \t]*)([0-9]+)"
    r"[ \t]*[,;][ \t]*([A-Za-z]+)([ \t]*=[ \t]*|[ \t]*)([0-9]+)[ \t]*\.?[ \t]*$"
)
RANK_MANIFEST = "d360d82e85f1fac1c349308e68255f54c22208876867029e8befadb1bec8ad5e"
SEED_RECEIPTS = {
    "reference": "1ba729a698a10415b557215209abc58fb274bd53abef9413fb4be72696c71df8",
    "replication": "23c8354d074ef30fd534bb002a5ed831c26cece2b7b0db05e127b6a233077676",
}


def read_pair(line, names, *, compact=False):
    """Use only the line and the vocabulary. A missing or ambiguous label gives no reading."""
    match = PAIR.search(line.strip())
    if not match:
        return None
    result = {}
    for label, sep, value in (match.group(1, 2, 3), match.group(4, 5, 6)):
        label = label.lower()
        if not compact and not sep:
            return None
        options = [n for n in names if n == label or (compact and n[0] == label)]
        if len(options) != 1 or options[0] in result:
            return None
        result[options[0]] = int(value)
    return result


def events(item, text, *, compact=False):
    """Leave missing steps in the denominator, even when the entire layout is unrecognized."""
    program = item["program"]
    names = list(program["start"])
    positions = layout(text)
    pairs = [read_pair(text[p:q], names, compact=compact) for _, p, q in positions] if positions else [None] * 12
    path = set(depends_on(program["operations"], item["query"]))
    state = program["start"]
    for i, (op, pair) in enumerate(zip(program["operations"], pairs, strict=True)):
        state = run(state, [op])
        if op["kind"] not in ("move", "swap"):
            continue
        x, y = op["bins"]
        if state[x] == state[y]:
            outcome = "equal"
        elif pair is None:
            outcome = "opaque" if positions else "layout"
        elif pair == {x: state[x], y: state[y]}:
            outcome = "exact"
        elif pair == {x: state[y], y: state[x]}:
            outcome = "reversed"
        else:
            outcome = "other"
        yield op["kind"], outcome, i not in path


def count(items, replies, seeds, *, compact=False):
    totals = {k: Counter() for k in ("swap", "move")}
    per_set = {}
    for item in items:
        group = per_set.setdefault(item["set_id"], Counter())
        for seed in seeds:
            text = replies[item["item_id"], seed]["reasoning"] or ""
            for kind, outcome, outside in events(item, text, compact=compact):
                c = totals[kind]
                c[outcome] += 1
                if outcome != "equal":
                    c["eligible"] += 1
                    group["eligible"] += 1
                    group["exact"] += int(outcome == "exact")
                    if outside:
                        c["outside"] += 1
                        c["outside_exact"] += int(outcome == "exact")
    return {**totals, "sets_exact_eligible": [[c["exact"], c["eligible"]] for c in per_set.values()]}


def summarize(items, arms, seeds):
    return {
        name: {mode: count(items, rows, seeds, compact=mode == "compact") for mode in ("full", "compact")}
        for name, rows in arms.items()
    }


def analyze():
    items, jobs = layouts()
    paired = dict(zip(("release", "adapter"), jobs["single_job"], strict=True))
    manifest = (ROOT / "sha256.json").read_bytes()
    if sha256(manifest).hexdigest() != RANK_MANIFEST:
        raise ValueError("Unexpected reward comparison archive")
    rank = {}
    for arm in ("ordinary", "permuted", "reversed"):
        folder = f"rank-direction-1-{arm}"
        verify_files(ROOT, json.loads(manifest), [f"{folder}/items.jsonl", f"{folder}/replies.jsonl"])
        if load(ROOT / folder / "items.jsonl") != items:
            raise ValueError("Different development questions")
        rank[arm] = index_rows(items, load(ROOT / folder / "replies.jsonl"), seeds=(0,))

    study = seed_recount.STUDY / "raw"
    if seed_stability_audit.audit(study)["receipt_sha256"] != SEED_RECEIPTS:
        raise ValueError("Unexpected training seed archive")
    fresh = seed_recount.roster()
    arms = {
        name: index_rows(fresh, load(study / folder / f"{name}.jsonl"), seeds=(0,))
        for name, folder in seed_recount.ARMS.items()
    }
    return {
        "paired_dev": summarize(items, paired, SEEDS),
        "rank_direction": summarize(items, rank, [0]),
        "seed_stability": summarize(fresh, arms, [0]),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), indent=2, sort_keys=True) + "\n")
