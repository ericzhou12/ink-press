"""The prompt-only comparison for a model trained to reason in fewer tokens: the same items with one sentence
added to the system message, after the instruction of Chain of Draft (arXiv 2502.18600).

Write a file: python -m competition.state_tracking.prompt_baseline --items items.jsonl --out drafted.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

from .readout import load

DRAFT_INSTRUCTION = "Reason step by step, and keep only a minimal draft of each step, five words at most."


def with_draft_instruction(items: list[dict]) -> list[dict]:
    """``items`` with DRAFT_INSTRUCTION appended to each system message and nothing else changed, so a reply is
    graded against the item it came from. Raises on an item whose first message is not a system message."""
    drafted = []
    for item in items:
        first, *rest = item["messages"]
        if first["role"] != "system":
            raise ValueError(f"{item['item_id']!r} opens on a {first['role']} message, not a system message")
        system = {"role": "system", "content": f"{first['content']} {DRAFT_INSTRUCTION}"}
        drafted.append(item | {"messages": [system, *rest]})
    return drafted


def without_draft_instruction(items: list[dict]) -> list[dict]:
    """``items`` with DRAFT_INSTRUCTION taken back out of each system message that ends on it: the roster a
    drafted file was made from. Items that never had the sentence come back equal."""
    plain = []
    for item in items:
        first, *rest = item["messages"]
        system = first | {"content": first["content"].removesuffix(f" {DRAFT_INSTRUCTION}")}
        plain.append(item | {"messages": [system, *rest]})
    return plain


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    blob = "".join(json.dumps(item, sort_keys=True) + "\n" for item in with_draft_instruction(load(a.items)))
    with open(a.out, "w") as f:
        f.write(blob)
    sys.stdout.write(f"{blob.count(chr(10))} items, sha256 {hashlib.sha256(blob.encode()).hexdigest()}\n")


if __name__ == "__main__":
    main()
