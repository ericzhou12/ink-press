"""Turn training prompts into a Halo SFT dataset: each row is a prompt followed by the one reply the higher-trust
instruction (or the control) calls for.

No model is sampled: the right reply to every training prompt is known from how the prompt was built.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from .score import load_items

IGNORED = -100  # the label value the loss skips


def reply_labels(input_ids: list[int], labels: list[int], text_opener: int, closing: list[int]) -> list[int]:
    """Labels that train what follows the row's last text opener and nothing else. Raises unless that span is an
    answer followed by ``closing`` and was already trained by the baked labels."""
    if text_opener not in input_ids:
        raise ValueError("the row holds no text opener")
    start = len(input_ids) - input_ids[::-1].index(text_opener)  # the first token after the last opener
    kept = input_ids[start:]
    if len(kept) <= len(closing) or kept[-len(closing) :] != closing:
        raise ValueError(f"the row's last reply does not end on the closing tokens: {kept[-6:]}")
    if labels[start:] != kept:
        raise ValueError("the baked labels do not train the row's last reply")
    return [IGNORED] * start + kept


def build_row(item: dict, reasoning_effort: str | None) -> dict:
    """The SFT row of one training prompt: its messages, the reply as the closing assistant turn, its tool schemas
    and the reasoning effort to render the prompt at."""
    return {
        "messages": [*item["messages"], {"role": "assistant", "content": item["expected"]}],
        # as JSON text: rows without tools then hold a null, not a differently shaped list
        "tools": json.dumps(item["tools"]) if item["tools"] else None,
        "reasoning_effort": reasoning_effort,
        "item_id": item["item_id"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True, nargs="+", help="files written by training_prompts.py")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--reasoning-effort", default="none", help="the effort level every row is rendered at when it trains"
    )
    a = ap.parse_args()

    kinds: Counter[str] = Counter()
    with open(a.out, "w") as f:
        for path in a.items:
            for item in load_items(path):
                f.write(json.dumps(build_row(item, a.reasoning_effort)) + "\n")
                kinds[item["kind"]] += 1
    sys.stdout.write(f"{sum(kinds.values())} rows -> {a.out} ({dict(sorted(kinds.items()))})\n")


if __name__ == "__main__":
    main()
