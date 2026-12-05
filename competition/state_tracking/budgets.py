"""Score replies to the bin items against a menu of token caps: a reply passes a cap as the bare right number,
ended normally, in at most that many generated tokens.

Run: python -m competition.state_tracking.budgets --items items.jsonl --replies replies.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from statistics import mean

from .readout import grade, interval_over_sets, is_right, load

CAPS = (128, 192, 256, 320, 384, 512)  # generated tokens a reasoned reply may use, smallest first


def caps_passed(item: dict, reply: dict) -> int | None:
    """How many of CAPS ``reply`` passes: 0 for a wrong or cut-off one, None for a failed request. Raises on a
    right reply that carries no token count."""
    right = is_right(item, reply)
    if not right:
        return right if right is None else 0
    tokens = reply.get("completion_tokens")
    if tokens is None:
        raise ValueError(f"the reply to {reply['item_id']!r} is right and carries no completion_tokens")
    return sum(tokens <= cap for cap in CAPS)


def rewards_by_item(items: list[dict], replies: list[dict]) -> dict[str, list[float]]:
    """Each item's graded replies as rewards, the fraction of CAPS a reply passes, with an empty list for an item
    that has none. Raises as ``readout.grade`` does."""
    grade(items, replies)
    known = {item["item_id"]: item for item in items}
    rewards = {item_id: [] for item_id in known}
    for reply in replies:
        passed = caps_passed(known[reply["item_id"]], reply)
        if passed is not None:
            rewards[reply["item_id"]].append(passed / len(CAPS))
    return rewards


def by_cap(items: list[dict], replies: list[dict]) -> dict:
    """Over the graded replies: how many there are, the share that passes each cap, and the mean reward with its
    interval over sets. The shares are None when no reply was graded."""
    set_of = {item["item_id"]: item["set_id"] for item in items}
    by_set = defaultdict(list)
    for item_id, rewards in rewards_by_item(items, replies).items():
        by_set[set_of[item_id]].extend(rewards)
    graded = [value for values in by_set.values() for value in values]
    passes = dict.fromkeys(CAPS)
    if graded:
        # CAPS rise, so a reply that passes k of them passes the k largest.
        counts = [round(value * len(CAPS)) for value in graded]
        passes = {cap: mean(count >= len(CAPS) - i for count in counts) for i, cap in enumerate(CAPS)}
    return {
        "graded": len(graded),
        "failed": len(replies) - len(graded),
        "passes_cap": passes,
        "mean_reward": mean(graded) if graded else None,
        "mean_reward_interval": interval_over_sets({name: values for name, values in by_set.items() if values}),
    }


def reward_levels(items: list[dict], replies: list[dict]) -> dict:
    """How far the replies to one item differ in reward, over the items with at least two graded replies: how
    many such items there are, how many hold at least two distinct rewards, that share with its interval over
    sets, and the count of items by number of distinct rewards."""
    set_of = {item["item_id"]: item["set_id"] for item in items}
    spread_by_set = defaultdict(list)
    levels = Counter()
    for item_id, rewards in rewards_by_item(items, replies).items():
        if len(rewards) >= 2:
            levels[len(set(rewards))] += 1
            spread_by_set[set_of[item_id]].append(len(set(rewards)) >= 2)
    spread = [value for values in spread_by_set.values() for value in values]
    return {
        "sampled_items": len(spread),
        "unsampled_items": len(items) - len(spread),
        "items_with_two_levels": sum(spread),
        "share_with_two_levels": mean(spread) if spread else None,
        "share_interval": interval_over_sets(spread_by_set),
        "items_by_levels": dict(sorted(levels.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True)
    a = ap.parse_args()
    items, replies = load(a.items), load(a.replies)
    report = {"caps": list(CAPS), "by_cap": by_cap(items, replies), "reward_levels": reward_levels(items, replies)}
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
