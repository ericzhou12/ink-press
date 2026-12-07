"""Synthetic calibration of ordered value extraction from short inventory notes.

Only messages go to the model. No saved model outputs or benchmark items are read.
"""

import json
import random
from collections import defaultdict

STYLES = ("initial", "spaced", "joined", "equation")
NAMES = (
    "azurite",
    "bronze",
    "copper",
    "dahlia",
    "egret",
    "fuchsia",
    "garnetwood",
    "hickory",
    "iriswood",
    "jasmine",
    "kestrel",
    "lilac",
    "mauve",
    "nectar",
    "opal",
    "pearl",
)
SYSTEM = (
    "Read one inventory note. Each bin can be named in full or by its unique capital initial. "
    "A number next to a bin name gives its value. For an equation, use the written result. "
    "Return only a JSON array of two values in the requested bin order. "
    "Use an integer for an explicitly assigned value and null for an absent or ambiguous assignment. "
    "An unlabelled list of numbers does not specify which bin holds which number."
)


def _segment(style, labels, x, y, amount):
    a, b = labels
    if style == "equation":
        return f"{a}={x + amount}-{amount}={x}, {b}={y - amount}+{amount}={y}"
    sep = {"initial": "=", "spaced": " ", "joined": ""}[style]
    return f"{a}{sep}{x}, {b}{sep}{y}"


def rows():
    """Return a fixed shuffled roster. In each pair only the two labels trade places."""
    rng = random.Random("halo-binding-probe-1")
    items = []
    for style in STYLES:
        for i in range(8):
            a, b = rng.sample(NAMES, 2)
            x, y = rng.sample(range(12, 90), 2)
            amount = rng.randint(2, 9)
            labels = [a[0].upper(), b[0].upper()] if style in ("initial", "equation") else [a, b]
            query = [a, b] if i % 2 == 0 else [b, a]
            variants = []
            if i < 6:
                pair_id = f"{style}-{i}"
                for swap in (False, True):
                    names = labels[::-1] if swap else labels
                    note = _segment(style, names, x, y, amount)
                    reverse = swap != bool(i % 2)
                    variants.append((note, [y, x] if reverse else [x, y], "reverse" if reverse else "same"))
            elif i == 6:
                pair_id = None
                # Keep one explicit assignment. Alternate which requested position is known.
                known = STYLES.index(style) % 2
                note = _segment(style, labels, x, y, amount).split(", ")[known]
                variants.append((note, [None, y] if known else [x, None], "missing"))
            else:
                pair_id = None
                variants.append((f"Unlabelled counts {x}, {y}", [None, None], "unlabelled"))
            for note, expected, condition in variants:
                question = f"Inventory note\n{note}\nRequested bin order\n{query[0]}, {query[1]}"
                items.append(
                    {
                        "item_id": f"binding-{rng.getrandbits(64):016x}",
                        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
                        "expected": expected,
                        "pair_id": pair_id,
                        "style": style,
                        "condition": condition,
                    }
                )
    rng.shuffle(items)
    return items


def _parse(text):
    if not isinstance(text, str):
        return None
    try:
        values = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(values, list) or len(values) != 2 or any(v is not None and type(v) is not int for v in values):
        return None
    return values


def score(items, replies):
    """Grade the full fixed roster, counting truncated, malformed and failed responses as wrong."""
    items, replies = list(items), list(replies)
    reference = {item["item_id"]: item for item in rows()}
    if len(items) != len(reference) or {r["item_id"]: r for r in items} != reference:
        raise ValueError("Changed calibration roster")
    answers = {r["item_id"]: r for r in replies}
    if len(replies) != len(reference) or answers.keys() != reference.keys():
        raise ValueError("Expected exactly one reply per calibration item")
    pairs = defaultdict(list)
    by_style = {s: {"ordered_correct": 0, "unordered_correct": 0, "pairs_both_correct": 0} for s in STYLES}
    condition_hits = dict.fromkeys(("same", "reverse", "missing", "unlabelled"), 0)
    errors = cutoffs = invalid = 0
    for uid, item in reference.items():
        reply = answers[uid]
        values = None
        if reply["error"] is not None:
            errors += 1
        elif reply["finish_reason"] == "length":
            cutoffs += 1
        elif reply["finish_reason"] != "stop":
            errors += 1
        else:
            values = _parse(reply["response"])
            invalid += values is None
        expected = item["expected"]
        right = expected == values
        condition_hits[item["condition"]] += right
        if item["pair_id"] is not None:
            stats = by_style[item["style"]]
            stats["ordered_correct"] += right
            stats["unordered_correct"] += right or values == expected[::-1]
            pairs[item["pair_id"]].append(right)
    for key, hits in pairs.items():
        by_style[key.split("-")[0]]["pairs_both_correct"] += all(hits)
    return {
        "n": len(items),
        "correct": sum(condition_hits.values()),
        "complete": errors == 0,
        "errors": errors,
        "cutoffs": cutoffs,
        "invalid": invalid,
        "paired_items": 2 * len(pairs),
        "ordered_correct": condition_hits["same"] + condition_hits["reverse"],
        "unordered_correct": sum(s["unordered_correct"] for s in by_style.values()),
        "pairs": len(pairs),
        "pairs_both_correct": sum(all(v) for v in pairs.values()),
        "controls": len(items) - 2 * len(pairs),
        "controls_correct": condition_hits["missing"] + condition_hits["unlabelled"],
        "by_style": by_style,
        "by_condition_correct": condition_hits,
    }
