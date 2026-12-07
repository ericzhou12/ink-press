"""Locate the length difference between short-first and shuffled rewards in saved replies."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from .rank_readout import audit
from .readout import is_right, load
from .written_updates import DIGITS, LABEL, RESULTS, updates

ROOT = RESULTS / "rank-direction-1" / "raw"
REVISION = "571ae517d81e7e6bf70cd7079192422e4c97d5ec"
TOKENIZER = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def layout(text):
    """Recognize an ordered pass only when each line-start label appears exactly once."""
    found = []
    pos = 0
    for line in text.splitlines(keepends=True):
        match = LABEL.match(line.rstrip("\r\n"))
        if match:
            found.append((int(match[1]), pos, pos + match.end(), pos + len(line)))
        pos += len(line)
    if [n for n, *_ in found] != list(range(1, 13)):
        return None
    return [(start, body, end) for _, start, body, end in found]


def classify(start, lines):
    """Assign a token crossing a boundary to the region where the token begins."""
    if start < lines[0][0]:
        return "before"
    for left, body, right in lines:
        if start < left:
            return "between"
        if start < right:
            return "label" if start < body else "body"
    return "after"


def measure(row, tokenizer, lines):
    text = row["reasoning"]
    encoded = tokenizer.encode(text, add_special_tokens=False)
    answer = tokenizer.encode(row["response"], add_special_tokens=False)
    if tokenizer.decode(encoded.ids) != text or tokenizer.decode(answer.ids) != row["response"]:
        raise ValueError("Visible text did not round trip")
    counts = Counter(classify(i, lines) for i, _ in encoded.offsets)
    counts["answer"] = len(answer.ids)
    counts["residual"] = row["completion_tokens"] - sum(counts.values())
    if counts["residual"] != 7:
        raise ValueError("Unexpected difference between re-encoded text and recorded length")
    return counts


def analyze(tokenizer):
    audit(ROOT, REVISION)
    items = load(RESULTS / "dev-eval-1/release/items.jsonl")
    arms = ("ordinary", "permuted")
    replies = {arm: {r["item_id"]: r for r in load(ROOT / f"rank-direction-1-{arm}/replies.jsonl")} for arm in arms}
    totals = {arm: Counter() for arm in arms}
    skipped = Counter()
    hits = Counter()
    summary = Counter()
    sets = set()
    for item in items:
        rows = {a: replies[a][item["item_id"]] for a in arms}
        delta = rows["permuted"]["completion_tokens"] - rows["ordinary"]["completion_tokens"]
        summary["full_saving"] += delta
        right = all(is_right(item, row) for row in rows.values())
        summary["both_right"] += right
        lines = {a: layout(row["reasoning"] or "") for a, row in rows.items()}
        if not right or not all(lines.values()):
            for a in arms:
                skipped[a] += rows[a]["completion_tokens"]
            continue
        sets.add(item["set_id"])
        summary["included"] += 1
        counts = {a: measure(rows[a], tokenizer, lines[a]) for a in arms}
        body = counts["permuted"]["body"] - counts["ordinary"]["body"]
        summary["body_shorter"] += body > 0
        summary["paired_saving"] += delta
        summary["body_saving"] += body
        if all(all(x[2] == y[0] for x, y in zip(ls[:-1], ls[1:], strict=True)) for ls in lines.values()):
            summary["consecutive"] += 1
            summary["consecutive_saving"] += delta
            summary["consecutive_body_saving"] += body
        truth = updates(item)
        for a in arms:
            totals[a].update(counts[a])
            for (_, start, end), (expected, _, _) in zip(lines[a], truth, strict=True):
                text = rows[a]["reasoning"][start:end]
                hits[a] += expected <= Counter(map(int, DIGITS.findall(text)))
    if not summary["included"]:
        raise ValueError("No matched numbered replies")
    return {
        "pairs": len(items),
        "sets_included": len(sets),
        "counts": dict(summary),
        "tokens": {
            a: {k: v[k] for k in ("before", "label", "body", "between", "after", "answer", "residual")}
            for a, v in totals.items()
        },
        "number_hits": dict(hits),
        "excluded_tokens": dict(skipped),
        "body_saving_bounds_all_pairs": [
            summary["body_saving"] - skipped["ordinary"],
            summary["body_saving"] + skipped["permuted"],
        ],
    }


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    data = args.tokenizer.read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKENIZER:
        raise ValueError("Expected the pinned Inkling tokenizer.json")
    sys.stdout.write(json.dumps(analyze(Tokenizer.from_str(data.decode())), indent=2) + "\n")
