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
