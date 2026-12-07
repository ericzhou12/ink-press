"""Does the short-first reward save more text on steps outside the answer path?"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .rank_text import ROOT, TOKENIZER, analyze, layout
from .readout import is_right, load
from .written_updates import RESULTS, updates

ARMS = ("ordinary", "permuted")


def residuals(matrix):
    """Remove the mean for each question and each step position within one set."""
    columns = [mean(col) for col in zip(*matrix, strict=True)]
    overall = mean(columns)
    for row in matrix:
        center = mean(row)
        for value, position in zip(row, columns, strict=True):
            yield value - center - position + overall


def contrast(rows):
    """Within a set, regress savings on off-path status with question and step fixed effects."""
    x, y = zip(*rows, strict=True)
    pairs = list(zip(residuals(x), residuals(y), strict=True))
    return sum(a * b for a, b in pairs), sum(a * a for a, _ in pairs)


def slope(parts):
    if not parts:
        return None
    numerator, denominator = zip(*parts, strict=True)
    return sum(numerator) / sum(denominator) if sum(denominator) > 1e-10 else None


def lengths(text, lines, tokenizer):
    # Match rank_text.measure: count a token where its first character falls.
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    return [sum(start <= i < end for i, _ in offsets) for _, start, end in lines]


def readout(rows):
    groups = defaultdict(list)
    arm_groups = {name: defaultdict(list) for name in ARMS}
    pooled = {False: [], True: []}
    for group, outside, short, shuffled in rows:
        savings = [b - a for a, b in zip(short, shuffled, strict=True)]
        groups[group].append((outside, savings))
        for name, tokens in zip(ARMS, (short, shuffled), strict=True):
            arm_groups[name][group].append((outside, tokens))
        for flag, a, b in zip(outside, short, shuffled, strict=True):
            pooled[flag].append((a, b))
    parts = {key: contrast(value) for key, value in sorted(groups.items())}
    summary = {}
    for outside, data in pooled.items():
        short, shuffled = zip(*data, strict=True)
        summary["outside" if outside else "on_path"] = {
            "steps": len(data),
            "short_tokens": sum(short),
            "shuffled_tokens": sum(shuffled),
            "mean_saving": mean(shuffled) - mean(short),
        }
    return {
        "questions": len(rows),
        "steps": summary,
        "outside_minus_on_adjusted": slope(parts.values()),
        "outside_minus_on_length": {
            name: slope([contrast(group) for group in sets.values()]) for name, sets in arm_groups.items()
        },
        "by_set": {key: slope([v]) for key, v in parts.items()},
        "omitting_set": {key: slope([v for k, v in parts.items() if k != key]) for key in parts},
    }


def run(tokenizer):
    prior = json.loads((ROOT.parent / "text.json").read_text())
    if analyze(tokenizer) != prior:
        raise ValueError("Original matched text comparison did not reproduce")
    answers = {arm: {r["item_id"]: r for r in load(ROOT / f"rank-direction-1-{arm}/replies.jsonl")} for arm in ARMS}
    included, consecutive = [], []
    for item in load(RESULTS / "dev-eval-1/release/items.jsonl"):
        rows = [answers[a][item["item_id"]] for a in ARMS]
        spans = [layout(r["reasoning"] or "") for r in rows]
        if not all(spans) or not all(is_right(item, r) for r in rows):
            continue
        sizes = [lengths(r["reasoning"], lines, tokenizer) for r, lines in zip(rows, spans, strict=True)]
        entry = (item["set_id"], [not on_path for _, _, on_path in updates(item)], *sizes)
        included.append(entry)
        if all(all(x[2] == y[0] for x, y in zip(lines[:-1], lines[1:], strict=True)) for lines in spans):
            consecutive.append(entry)
    report = {"all_matched": readout(included), "consecutive": readout(consecutive)}
    for name, prefix in (("all_matched", ""), ("consecutive", "consecutive_")):
        table = report[name]["steps"]
        if (
            sum(x["shuffled_tokens"] - x["short_tokens"] for x in table.values())
            != prior["counts"][prefix + "body_saving"]
        ):
            raise ValueError("Step attribution changed")
    return report


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    data = parser.parse_args().tokenizer.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER:
        raise ValueError("Expected the pinned Inkling tokenizer")
    sys.stdout.write(json.dumps(run(Tokenizer.from_str(data.decode())), indent=2, allow_nan=False) + "\n")
