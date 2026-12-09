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
ASSIGNMENT = re.compile(
    r"(?<![a-zA-Z0-9_])([a-zA-Z]+)[ \t]*(?:=[ \t]*)?"
    r"(?:[0-9]+[ \t]*(?:[+-][ \t]*[0-9]+[ \t]*)?(?:->|=>|=)[ \t]*)?"
    r"([0-9]+)(?=$|[ \t]*[,;.)\]](?![0-9])|[ \t]+[A-Za-z(])"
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


def read_ledger(line, names):
    """Look anywhere for labeled values, including full inventories and equation results.

    Keep at most one distinct value per bin. Never choose between alternatives using the simulator.
    """
    values = {n: set() for n in names}
    for label, number in ASSIGNMENT.findall(line.strip()):
        label = label.lower()
        options = [n for n in names if label in (n, n[0])]
        if len(options) == 1:
            values[options[0]].add(int(number))
    return {n: next(iter(v)) for n, v in values.items() if len(v) == 1}


def observations(item, text, mode):
    """Leave missing steps in the denominator, even when the entire layout is unrecognized."""
    program = item["program"]
    names = list(program["start"])
    positions = layout(text)
    if mode not in ("full", "compact", "ledger"):
        raise ValueError("Unknown reading rule")
    pairs = [None] * 12
    if positions:
        for j, (_, p, q) in enumerate(positions):
            line = text[p:q]
            pairs[j] = (
                read_ledger(line, names) if mode == "ledger" else read_pair(line, names, compact=mode == "compact")
            )
    path = set(depends_on(program["operations"], item["query"]))
    state = program["start"]
    for i, (op, pair) in enumerate(zip(program["operations"], pairs, strict=True)):
        state = run(state, [op])
        if op["kind"] not in ("move", "swap"):
            continue
        x, y = op["bins"]
        if mode == "ledger":
            pair = {x: pair[x], y: pair[y]} if pair and x in pair and y in pair else None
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
        yield i, op["kind"], outcome, i not in path, pair, state


def events(item, text, *, mode="full"):
    for _, kind, outcome, outside, _, _ in observations(item, text, mode):
        yield kind, outcome, outside


def count(items, replies, seeds, *, mode="full"):
    totals = {k: Counter() for k in ("swap", "move")}
    per_set = {}
    for item in items:
        group = per_set.setdefault(item["set_id"], Counter())
        for seed in seeds:
            text = replies[item["item_id"], seed]["reasoning"] or ""
            for kind, outcome, outside in events(item, text, mode=mode):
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
        name: {mode: count(items, rows, seeds, mode=mode) for mode in ("full", "compact", "ledger")}
        for name, rows in arms.items()
    }


def disagreements(items, arms, seeds, mode):
    """Compare two arms on the same steps. Replace only the two named counts, then continue exactly."""
    matched = Counter()
    notes = {a: [] for a in arms}
    for item in items:
        ops = item["program"]["operations"]
        for seed in seeds:
            rows = {a: replies[item["item_id"], seed] for a, replies in arms.items()}
            steps = [observations(item, row["reasoning"] or "", mode) for row in rows.values()]
            for readings in zip(*steps, strict=True):
                if readings[0][2] == "equal":
                    continue
                common = all(r[2] != "layout" for r in readings)
                readable = all(r[4] is not None and set(r[4]) == set(ops[r[0]]["bins"]) for r in readings)
                for arm, (i, _, outcome, _, pair, state) in zip(arms, readings, strict=True):
                    if common:
                        matched[arm + "_layout_exact"] += int(outcome == "exact")
                    if readable:
                        matched[arm + "_both_readable_exact"] += int(outcome == "exact")
                    if outcome not in ("reversed", "other") or set(pair) != set(ops[i]["bins"]):
                        continue
                    remainder = ops[i + 1 :]
                    end = run(state, remainder)
                    written_end = run(state | pair, remainder, allow_negative=True)
                    query = item["query"]
                    notes[arm].append(
                        {
                            "question": item["item_id"],
                            "seed": seed,
                            "step": i + 1,
                            "different_counts": {k: [state[k], v] for k, v in pair.items() if state[k] != v},
                            "changed_final_bins": sorted(n for n in end if end[n] != written_end[n]),
                            "changes_query": written_end[query] != end[query],
                            "reported_matches_continuation": str(written_end[query])
                            == (rows[arm]["response"] or "").strip(),
                        }
                    )
                matched["both_layouts"] += int(common)
                matched["both_readable"] += int(readable)
    return {"matched": matched, "disagreements": notes}


def archives():
    """Return verified development rosters and indexed replies without grading them."""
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
    return items, paired, rank, fresh, arms


def analyze():
    items, paired, rank, fresh, arms = archives()
    return {
        "paired_dev": summarize(items, paired, SEEDS),
        "paired_checks": {mode: disagreements(items, paired, SEEDS, mode) for mode in ("full", "ledger")},
        "reward_check": disagreements(items, {k: rank[k] for k in ("ordinary", "permuted")}, [0], "ledger"),
        "rank_direction": summarize(items, rank, [0]),
        "seed_stability": summarize(fresh, arms, [0]),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), indent=2, sort_keys=True) + "\n")
