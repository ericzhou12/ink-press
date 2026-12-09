"""Retrospective two-model replay under one generated-token allowance per Gym question.

Keep any normally stopped first answer that fits, even if wrong. Otherwise spend the
first allocation and start the other model from the original prompt. Neither recorded
draw is extrapolated past its 1,536-token cap. No prompts, answer keys or calls needed.
"""

import json
import sys
from itertools import accumulate, permutations

from .cutoff_replay import load
from .reward_transfer_sensitivity import LIMIT, PRIMARY


def curve(pairs, budget):
    """Count correct answers at each first allocation from zero to min(budget, LIMIT).

    If the leftover allowance exceeds LIMIT it goes unused beyond LIMIT. A second
    reply can count only before the first normal stop and while its own length fits.
    The two disjoint intervals of success let us add each question in constant time.
    """
    if type(budget) is not int or not 0 <= budget <= 2 * LIMIT:
        raise ValueError("Invalid shared budget")
    end = min(budget, LIMIT) + 1
    counts = [0] * (end + 1)
    for first, backup in pairs:
        stop = end if first.cutoff else min(first.tokens, end)
        if first.right:
            counts[stop] += 1
        if backup.right and backup.tokens <= budget:
            counts[0] += 1
            counts[min(stop, budget - backup.tokens + 1)] -= 1
    return list(accumulate(counts[:-1]))


def minimum(pairs, target):
    """Find the least total allowance attaining the target, permitting unused tokens."""
    if max(curve(pairs, 2 * LIMIT)) < target:
        return None
    low, high = 0, 2 * LIMIT
    while low < high:
        mid = (low + high) // 2
        if max(curve(pairs, mid)) >= target:
            high = mid
        else:
            low = mid + 1
    split = next(i for i, count in enumerate(curve(pairs, high)) if count >= target)
    second = high - split
    switches = [b for a, b in pairs if second and (a.cutoff or a.tokens > split)]
    tokens = sum(min(a.tokens, split) for a, _ in pairs) + sum(min(b.tokens, second) for b in switches)
    return {"budget": high, "first": split, "second": second, "backups": len(switches), "tokens": tokens}


def compare(arms, ids):
    """All six orders and every nontrivial split. The two endpoints are single models."""
    single = {name: sum(arm[k].right for k in ids) for name, arm in arms.items()}
    best = max(single.values())
    comparisons = {}
    for a, b in permutations(arms, 2):
        pairs = [(arms[a][k], arms[b][k]) for k in ids]
        counts = curve(pairs, LIMIT)
        interior = counts[1:-1]
        comparisons[f"{a}_then_{b}"] = {
            "half": counts[LIMIT // 2],
            "best": max(interior),
            "ties_best_single": interior.count(best),
            "beats_best_single": sum(c > best for c in interior),
            "minimum_to_beat_single": minimum(pairs, best + 1),
        }
    return {"single": single, "splits": comparisons}


def report():
    arms = load()  # Verifies sealed reply and grade hashes and one-to-one joins, including all controls.
    reference = arms["release"]
    ids = [k for k, r in reference.items() if r.task in PRIMARY]
    result = compare(arms, ids)
    for unit, groups in (
        ("question", [[k] for k in ids]),
        ("task", [[k for k in ids if reference[k].task == t] for t in sorted(PRIMARY)]),
    ):
        wins = []
        for group in groups:
            keep = [k for k in ids if k not in group]
            subset = compare(arms, keep)
            for order, values in subset["splits"].items():
                if values["beats_best_single"]:
                    wins.append(
                        {
                            "omitted_task": reference[group[0]].task,
                            "omitted_lengths": {name: arm[group[0]].tokens for name, arm in arms.items()}
                            if unit == "question"
                            else None,
                            "best_single": max(subset["single"].values()),
                            "order": order,
                            **values,
                        }
                    )
        result["omit_one_" + unit] = {"subsets": len(groups), "improving_orders": wins}
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2) + "\n")
