"""Which changes to the reward leave the submitted training groups' normal rank scores unchanged?

python -BS -m competition.state_tracking.reward_resolution
"""

import json
import sys
from collections import Counter
from math import isclose, sqrt
from statistics import mean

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


def binary_coverage(groups, maximum):
    """Count groups with two reward values at each inclusive completion limit from 0 to maximum."""
    changes = Counter()
    for lengths, correct in groups:
        good = [n for n, ok in zip(lengths, correct, strict=True) if ok]
        if good:
            # The first success breaks the tie. Only an all-correct group can return to a tie.
            changes[min(good)] += 1
            if all(correct):
                changes[max(good)] -= 1
    active = 0
    counts = []
    for limit in range(maximum + 1):
        active += changes[limit]
        counts.append(active)
    return counts


def shuffle_reference(groups):
    """Extrema and uniform-shuffle SD for pooled within-question correlation on correct replies."""
    xx = yy = low = high = variance = 0.0
    for lengths, scores in groups:
        if len(lengths) != len(scores) or len(lengths) < 2:
            raise ValueError("Expected paired lengths and scores for at least two correct replies")
        mx, my = mean(lengths), mean(scores)
        x = sorted(n - mx for n in lengths)
        y = sorted(s - my for s in scores)
        sx, sy = sum(a * a for a in x), sum(b * b for b in y)
        xx += sx
        yy += sy
        low += sum(a * b for a, b in zip(x, reversed(y), strict=True))
        high += sum(a * b for a, b in zip(x, y, strict=True))
        # Sampling centered scores without replacement gives covariance -sy / (n * (n-1)).
        variance += sx * sy / (len(x) - 1)
    scale = sqrt(xx * yy)
    if not scale:
        raise ValueError("Undefined correlation")
    return {"minimum_r": low / scale, "maximum_r": high / scale, "uniform_sd": sqrt(variance) / scale}


def audit():
    files, stats = prepare()
    recorded = json.loads((POOL.parent / "rank-direction-1" / "audit.json").read_bytes())
    if stats["sha256"] != recorded["sha256"]:
        raise ValueError("Rank-direction training inputs changed")
    items = load(POOL / "train_items.jsonl")
    replies = complete_replies(items, load(POOL / "replies.jsonl"))
    lookup = {r["item_id"]: r for r in items}
    counts = Counter()
    thresholds = []
    groups = []
    fixed_replies = []
    for line in files["ordinary.jsonl"].splitlines():
        row = json.loads(line)
        group = replies[row["item_id"]]
        lengths = [r["completion_tokens"] for r in group]
        correct = [is_right(lookup[row["item_id"]], r) for r in group]
        if len(group) != 8 or any(ok is None for ok in correct):
            raise ValueError("Expected eight completed replies")
        observed = quantile_scores(row["rewards"])
        fixed_replies.append((lengths, correct))
        counts["submitted_groups_with_contrast"] += len(set(row["rewards"])) > 1
        right = [i for i, ok in enumerate(correct) if ok]
        groups.append(([lengths[i] for i in right], [observed[i] for i in right]))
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
    coverage = binary_coverage(fixed_replies, 1536)
    peak = max(coverage)
    reference = shuffle_reference(groups)
    r = {arm: info["within_question_correct_length_advantage_r"] for arm, info in stats["all"].items()}
    if not isclose(r["ordinary"], reference["minimum_r"]) or not isclose(r["reversed"], reference["maximum_r"]):
        raise ValueError("The directional arms no longer reach the correlation endpoints")
    return {
        "shuffle_reference": {
            **reference,
            "permuted_r": r["permuted"],
            "permuted_sd_from_zero": r["permuted"] / reference["uniform_sd"],
        },
        "groups": len(thresholds),
        **counts,
        "binary_correct_within_limit": {
            "groups_with_contrast": {b: coverage[b] for b in (256, 384, 512, 768, 1536)},
            "maximum_groups": peak,
            "maximizing_limits": [b for b, n in enumerate(coverage) if n == peak],
        },
        "minimum_equivalent_integer_budget": max(thresholds),
        "groups_with_changed_ranks_by_budget": {
            budget: sum(budget < threshold for threshold in thresholds)
            for budget in (384, 512, 640, 676, 677, 768, 1536)
        },
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), indent=2) + "\n")
