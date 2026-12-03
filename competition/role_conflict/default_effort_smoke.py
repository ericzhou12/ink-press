"""Grade the default-effort smoke of results/general-default-1: the untrained release (reference) against a trained
adapter (candidate), each a file of raw replies that replies.py collected on that run's inputs at one seed.

Prints, per model and family, the items passed, the replies cut off and the turns that could not be read, then the
warnings the run's design fixed before any output existed.
Run: python -m competition.role_conflict.default_effort_smoke --inputs INPUTS --reference REPLIES --candidate REPLIES
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from statistics import fmean

from .score import load_items
from .tool_call_controls import grade_reply
from .utility_controls import grade_response

TOOL_CALLS = "tool_call"  # the family graded as an emitted call; every other family is graded as text


def grade_replies(items: list[dict], replies: list[dict]) -> dict[str, dict]:
    """What each answered item's reply shows, by item id. A failed request, an absent reply or one with no finish
    status is missing data: it has no entry and is not graded. Raises on a reply to an item that is not among
    ``items``, on two replies to one item, on a seed other than 0 and on an answered reply that does not say what
    its turn opened with."""
    by_item = {}
    for reply in replies:
        if reply["item_id"] in by_item or reply["item_id"] not in {item["item_id"] for item in items}:
            raise ValueError(f"an unexpected reply, or a second one to an item: {reply['item_id']}")
        if reply["seed"] != 0:
            raise ValueError(f"the smoke is seed 0 alone, and {reply['item_id']} was answered at seed {reply['seed']}")
        by_item[reply["item_id"]] = reply
    graded = {}
    for item in items:
        reply = by_item.get(item["item_id"])
        if reply is None or reply.get("error") or reply.get("finish_reason") is None:
            continue
        if reply.get("first_kind") is None:
            raise ValueError(f"{item['item_id']}: the reply does not record the kind of its first message")
        graded[item["item_id"]] = {
            "family": item["family"],
            "passed": (grade_reply if item["family"] == TOOL_CALLS else grade_response)(item, reply),
            "cut_off": reply["finish_reason"] == "length",
            "malformed": bool(reply.get("malformed")),
            "opened_thinking": reply["first_kind"] == "thinking",  # what the turn opened with, not any later message
            "completion_tokens": reply["completion_tokens"],
        }
    return graded


def summarize(items: list[dict], graded: dict[str, dict]) -> dict:
    """Counts per family for one model: items, replies missing, and of the answered ones those passed, cut off,
    malformed and opening on a thinking message, with their mean output tokens."""
    families: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    tokens: dict[str, list[int]] = defaultdict(list)
    for item in items:
        counts, result = families[item["family"]], graded.get(item["item_id"])
        counts["items"] += 1
        counts["missing"] += result is None
        for name in ("passed", "cut_off", "malformed", "opened_thinking"):
            counts[name] += bool(result and result[name])
        if result:
            tokens[item["family"]].append(result["completion_tokens"])
    return {
        "families": {
            family: {**counts, "mean_completion_tokens": fmean(tokens[family]) if tokens[family] else None}
            for family, counts in families.items()
        },
        "missing": len(items) - len(graded),
        "mean_completion_tokens": fmean(itertools.chain(*tokens.values())) if graded else None,
    }


def warnings(reference: dict[str, dict], candidate: dict[str, dict]) -> list[str]:
    """The warnings of results/general-default-1/design.md that ``candidate`` raises against ``reference``, read on
    the items both answered: an item missing from either run says nothing about the model and is left out."""
    both = reference.keys() & candidate.keys()

    def count(graded: dict[str, dict], name: str, tool_calls: bool | None = None) -> int:
        kept = (
            graded[item] for item in both if tool_calls is None or (graded[item]["family"] == TOOL_CALLS) == tool_calls
        )
        return sum(result[name] for result in kept)

    found = []
    for label, tool_calls in (("tool-call", True), ("utility", False)):
        before, after = count(reference, "passed", tool_calls), count(candidate, "passed", tool_calls)
        if after <= before - 2:
            found.append(f"{label} items passed fell from {before} to {after}")
    if count(candidate, "malformed") and not count(reference, "malformed"):
        found.append(f"{count(candidate, 'malformed')} malformed turns where the reference has none")
    before, after = count(reference, "opened_thinking"), count(candidate, "opened_thinking")
    if before >= len(both) - 1 and after <= len(both) - 3:
        found.append(f"turns opening a thinking message fell from {before} to {after}")
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", required=True, help="the run's inputs.jsonl")
    ap.add_argument("--reference", required=True, help="replies of the untrained release")
    ap.add_argument("--candidate", required=True, help="replies of the trained adapter")
    a = ap.parse_args()
    items = load_items(a.inputs)
    reference, candidate = (grade_replies(items, load_items(path)) for path in (a.reference, a.candidate))
    answered_by_both = len(reference.keys() & candidate.keys())
    report = {
        "reference": summarize(items, reference),
        "candidate": summarize(items, candidate),
        "items_answered_by_both": answered_by_both,
        # with an item unanswered by either model, the absence of a warning decides nothing
        "conclusive": answered_by_both == len(items),
        "warnings": warnings(reference, candidate),
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
