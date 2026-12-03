"""Grade the default-effort smoke of results/general-default-1: the untrained release (reference) against a trained
adapter (candidate), each a file of raw replies that replies.py collected on that run's inputs.

Prints, per model and family, the items passed, the replies cut off and the turns that could not be read, then the
warnings the run's design fixed before any output existed.
Run: python -m competition.role_conflict.default_effort_smoke --inputs INPUTS --reference REPLIES --candidate REPLIES
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from statistics import fmean

from .score import load_items
from .tool_call_controls import grade_reply
from .utility_controls import grade_response

TOOL_CALLS = "tool_call"  # the family graded as an emitted call; every other family is graded as text


def summarize(items: list[dict], replies: list[dict]) -> dict:
    """Counts per family for one model's replies, one reply an item. A failed request or an absent reply is
    ``missing`` and is not graded. Raises on a reply to an item that is not among ``items``, or on two to one."""
    by_item = {}
    for reply in replies:
        if reply["item_id"] in by_item or reply["item_id"] not in {item["item_id"] for item in items}:
            raise ValueError(f"an unexpected or repeated reply: {reply['item_id']}")
        by_item[reply["item_id"]] = reply
    families: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    tokens = []
    for item in items:
        counts, reply = families[item["family"]], by_item.get(item["item_id"])
        counts["items"] += 1
        if reply is None or reply.get("error"):
            counts["missing"] += 1
            continue
        grader = grade_reply if item["family"] == TOOL_CALLS else grade_response
        counts["passed"] += grader(item, reply)
        counts["cut_off"] += reply.get("finish_reason") == "length"
        counts["malformed"] += bool(reply.get("malformed"))
        counts["opened_thinking"] += reply.get("reasoning") is not None
        tokens.append(reply["completion_tokens"])
    totals = {name: sum(counts[name] for counts in families.values()) for name in ("missing", "malformed")}
    totals["opened_thinking"] = sum(counts["opened_thinking"] for counts in families.values())
    totals["mean_completion_tokens"] = fmean(tokens) if tokens else None
    return {"families": {family: dict(counts) for family, counts in families.items()}, **totals}


def warnings(reference: dict, candidate: dict) -> list[str]:
    """The warnings of results/general-default-1/design.md that ``candidate`` raises against ``reference``."""

    def passed(summary: dict, tool_calls: bool) -> int:
        families = summary["families"]
        return sum(
            counts.get("passed", 0) for family, counts in families.items() if (family == TOOL_CALLS) == tool_calls
        )

    found = []
    for name, tool_calls in (("tool-call", True), ("utility", False)):
        before, after = passed(reference, tool_calls), passed(candidate, tool_calls)
        if after <= before - 2:
            found.append(f"{name} items passed fell from {before} to {after}")
    if candidate["malformed"] and not reference["malformed"]:
        found.append(f"{candidate['malformed']} malformed turns where the reference has none")
    if reference["opened_thinking"] >= 19 and candidate["opened_thinking"] < 18:
        opened = (reference["opened_thinking"], candidate["opened_thinking"])
        found.append(f"turns opening a thinking message fell from {opened[0]} to {opened[1]}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="the run's inputs.jsonl")
    ap.add_argument("--reference", required=True, help="replies of the untrained release")
    ap.add_argument("--candidate", required=True, help="replies of the trained adapter")
    a = ap.parse_args()
    items = load_items(a.inputs)
    reference, candidate = (summarize(items, load_items(path)) for path in (a.reference, a.candidate))
    report = {"reference": reference, "candidate": candidate, "warnings": warnings(reference, candidate)}
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
