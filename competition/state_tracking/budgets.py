"""Score replies to the bin items by the token budgets they fit in: the overthinking-adjusted accuracy of
OptimalThinkingBench (arXiv 2508.13141), with the largest budget scaled to the length of an item's list.

Run: python -m competition.state_tracking.budgets --items items.jsonl --replies replies.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from statistics import mean, median

from .generator import LENGTH
from .readout import grade, interval_over_sets, is_right, load

# Budgets in generated tokens for a list of LENGTH operations, smallest first; a longer list scales them. The
# last is the largest budget, past which a right reply earns nothing.
CAPS = (128, 192, 256, 320, 384, 512, 640, 768)
SPREAD_NEEDED = 0.15  # how far under its group's median the shortest right reply must be for the group to count


def caps_for(item: dict) -> tuple[int, ...]:
    """CAPS scaled to the length of ``item``'s list."""
    return tuple(cap * item["length"] // LENGTH for cap in CAPS)


def credit_for_tokens(item: dict, tokens: int) -> float:
    """What a right reply of ``tokens`` generated tokens earns on ``item``: the share of the budgets from 0 to the
    item's largest that it fits in, which is 1 less the tokens over that largest budget, floored at 0."""
    return max(0.0, 1 - tokens / caps_for(item)[-1])


def credit(item: dict, reply: dict) -> float | None:
    """``credit_for_tokens`` for a right ``reply``, 0 for a wrong or cut-off one, None for a failed request.
    Raises on a right reply that carries no token count."""
    right = is_right(item, reply)
    if not right:
        return right if right is None else 0.0
    tokens = reply.get("completion_tokens")
    if tokens is None:
        raise ValueError(f"the reply to {reply['item_id']!r} is right and carries no completion_tokens")
    return credit_for_tokens(item, tokens)


def by_budget(items: list[dict], replies: list[dict]) -> dict:
    """Over the graded replies: how many there are, the share right, the share right within each cap (keyed by
    the cap at LENGTH operations), and the mean credit with its interval over sets. The shares are None when no
    reply was graded. Raises as ``readout.grade`` does."""
    grade(items, replies)
    known = {item["item_id"]: item for item in items}
    credits_by_set = defaultdict(list)
    rights = []
    within = {cap: [] for cap in CAPS}
    for reply in replies:
        item = known[reply["item_id"]]
        value = credit(item, reply)
        if value is None:
            continue
        credits_by_set[item["set_id"]].append(value)
        right = is_right(item, reply)
        rights.append(right)
        for cap, scaled in zip(CAPS, caps_for(item), strict=True):
            within[cap].append(right and reply["completion_tokens"] <= scaled)
    credits = [value for values in credits_by_set.values() for value in values]
    return {
        "graded": len(rights),
        "failed": len(replies) - len(rights),
        "cut_off": sum(reply.get("finish_reason") == "length" for reply in replies),
        "right": mean(rights) if rights else None,
        "right_within_cap": {cap: mean(passed) if passed else None for cap, passed in within.items()},
        "mean_credit": mean(credits) if credits else None,
        "mean_credit_interval": interval_over_sets(credits_by_set),
    }


def paired_credit_difference(items: list[dict], first: list[dict], second: list[dict], seeds: list[int]) -> dict:
    """The mean credit of ``second`` less that of ``first`` over the (item, seed) pairs both have graded, with its
    interval over sets, whose seeds stay together. Also the scheduled pairs (every item at every seed), how many
    each side is missing, and the least and most the difference could be over all scheduled pairs if each missing
    reply had earned anything from 0 to 1. The difference is None where they share no pair. Raises as
    ``readout.grade`` does, and on a reply at a seed outside ``seeds``."""
    known = {item["item_id"]: item for item in items}
    scheduled = [(item_id, seed) for item_id in known for seed in seeds]
    credits = []
    for replies in (first, second):
        grade(items, replies)
        stray = sorted({reply["seed"] for reply in replies} - set(seeds))
        if stray:
            raise ValueError(f"replies at seeds {stray} are outside the scheduled seeds {seeds}")
        side = {(reply["item_id"], reply["seed"]): credit(known[reply["item_id"]], reply) for reply in replies}
        credits.append({key: value for key, value in side.items() if value is not None})
    before, after = credits
    by_set = defaultdict(list)
    for key in before.keys() & after.keys():
        by_set[known[key[0]]["set_id"]].append(after[key] - before[key])
    differences = [value for values in by_set.values() for value in values]
    least = [after.get(key, 0.0) - before.get(key, 1.0) for key in scheduled]
    most = [after.get(key, 1.0) - before.get(key, 0.0) for key in scheduled]
    return {
        "scheduled_pairs": len(scheduled),
        "first_missing": len(scheduled) - len(before),
        "second_missing": len(scheduled) - len(after),
        "both_graded": len(differences),
        "difference": mean(differences) if differences else None,
        "interval": interval_over_sets(by_set),
        "bounds_with_missing": [mean(least), mean(most)] if scheduled else None,
    }


def spread_of_right_replies(items: list[dict], replies: list[dict]) -> dict:
    """How far the right replies to one item differ in length. An item is eligible with at least two right
    replies, wide when its shortest right reply is at least SPREAD_NEEDED under its median right reply, and
    qualifying when it is wide and its right replies earn at least two different credits, which two replies past
    the largest budget do not. Returns those counts over all of ``items``, the median gap over eligible items, and
    the qualifying share of all items with its interval over sets. Raises as ``readout.grade`` does."""
    grade(items, replies)
    known = {item["item_id"]: item for item in items}
    lengths = defaultdict(list)
    for reply in replies:
        if is_right(known[reply["item_id"]], reply):
            lengths[reply["item_id"]].append(reply["completion_tokens"])
    eligible = {item_id: tokens for item_id, tokens in lengths.items() if len(tokens) >= 2}
    gaps = {item_id: 1 - min(tokens) / median(tokens) for item_id, tokens in eligible.items()}
    wide = {item_id for item_id, gap in gaps.items() if gap >= SPREAD_NEEDED}
    two_credits = {
        item_id
        for item_id, tokens in eligible.items()
        if len({credit_for_tokens(known[item_id], count) for count in tokens}) >= 2
    }
    qualifying_by_set = defaultdict(list)
    for item_id, item in known.items():
        qualifying_by_set[item["set_id"]].append(item_id in wide & two_credits)
    return {
        "items": len(items),
        "eligible_items": len(eligible),
        "wide_items": len(wide),
        "items_with_two_credits": len(two_credits),
        "qualifying_items": len(wide & two_credits),
        "median_gap": median(gaps.values()) if gaps else None,
        "qualifying_share_of_all": len(wide & two_credits) / len(items) if items else None,
        "qualifying_share_interval": interval_over_sets(qualifying_by_set),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True)
    a = ap.parse_args()
    items, replies = load(a.items), load(a.replies)
    report = {"by_budget": by_budget(items, replies), "spread": spread_of_right_replies(items, replies)}
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
