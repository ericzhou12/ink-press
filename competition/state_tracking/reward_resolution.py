"""Which changes to the reward leave the submitted training groups' normal rank scores unchanged?

python -BS -m competition.state_tracking.reward_resolution
"""

import json
import sys
from collections import Counter

from .pool import complete_replies
from .rank_direction import prepare
from .readout import is_right, load
from .shuffle_reward import POOL, quantile_scores


def minimum_budget(lengths, correct):
    """First integer budget preserving all correct ranks above all errors, with equal lengths tied."""
    distinct = sorted({n for n, ok in zip(lengths, correct, strict=True) if ok})
    if not distinct or (all(correct) and len(distinct) < 2):
        raise ValueError("No within-group ordering")
    # Only the bottom rank can reach zero without creating a tie. Errors already occupy it in mixed groups.
    return 1 + (distinct[-2] if all(correct) else distinct[-1])


def audit():
    files, _ = prepare()
    items = load(POOL / "train_items.jsonl")
    replies = complete_replies(items, load(POOL / "replies.jsonl"))
    lookup = {r["item_id"]: r for r in items}
    counts = Counter()
    thresholds = []
    for line in files["ordinary.jsonl"].splitlines():
        row = json.loads(line)
        group = replies[row["item_id"]]
        lengths = [r["completion_tokens"] for r in group]
        correct = [is_right(lookup[row["item_id"]], r) for r in group]
        if len(group) != 8 or any(ok is None for ok in correct):
            raise ValueError("Expected eight completed replies")
        observed = quantile_scores(row["rewards"])
        pure_length = quantile_scores([-n for n in lengths])
        ordered = quantile_scores([-n if ok else -max(lengths) - 1 for n, ok in zip(lengths, correct, strict=True)])
        if ordered != observed:
            raise ValueError("The original floor changes the ordering in this pool")
        threshold = minimum_budget(lengths, correct)
        thresholds.append(threshold)
        counts["all_correct_groups"] += all(correct)
        counts["changed_groups_without_correctness"] += observed != pure_length
        for actual, unchecked, ok in zip(observed, pure_length, correct, strict=True):
            counts["completions"] += 1
            counts["wrong"] += not ok
            counts["wrong_positive_without_correctness"] += not ok and unchecked > 0
            counts["changed_scores_without_correctness"] += actual != unchecked
            counts["opposite_signs_without_correctness"] += actual * unchecked < 0
    return {
        "groups": len(thresholds),
        **counts,
        "minimum_equivalent_integer_budget": max(thresholds),
        "groups_with_changed_ranks_by_budget": {
            budget: sum(budget < threshold for threshold in thresholds)
            for budget in (384, 512, 640, 676, 677, 768, 1536)
        },
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), indent=2) + "\n")
