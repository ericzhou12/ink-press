"""Change one correct reply's reward at a time and recompute every within-question rank."""

import json
import sys
from collections import Counter
from math import isclose

from .budgets import caps_for
from .pool import complete_replies
from .rank_direction import prepare
from .readout import is_right, load
from .shuffle_reward import POOL, quantile_scores


def perturb(credits, i, penalty):
    """Credits are exact integer token margins. A hard veto ties the reply with all errors."""
    if credits[i] <= 0 or min(credits) < 0 or (penalty is not None and penalty < 0):
        raise ValueError("Expected a positive margin and nonnegative penalty")
    changed = credits.copy()
    changed[i] = 0 if penalty is None else max(1, credits[i] - penalty)
    before, after = quantile_scores(credits), quantile_scores(changed)
    flips = [a * b < 0 for a, b in zip(before, after, strict=True)]
    return Counter(
        interventions=1,
        interventions_changing_ranks=int(before != after),
        changed_scores=sum(a != b for a, b in zip(before, after, strict=True)),
        positive_to_negative=int(before[i] > 0 > after[i]),
        other_sign_flips=sum(flips) - int(flips[i]),
        other_negative_to_positive=sum(a < 0 < b for a, b in zip(before, after, strict=True)),
        intervened_on_positive=int(before[i] > 0),
        tied_with_existing_zero=int(changed[i] == 0 and 0 in credits),
    )


def audit():
    files, stats = prepare()
    reference = json.loads((POOL.parent / "rank-direction-1" / "audit.json").read_bytes())
    if stats["sha256"] != reference["sha256"]:
        raise ValueError("Training data changed")
    items = load(POOL / "train_items.jsonl")
    by_id = {r["item_id"]: r for r in items}
    groups = complete_replies(items, load(POOL / "replies.jsonl"))
    totals = {k: Counter() for k in ("veto", "32", "8", "1")}
    counts = Counter()
    for line in files["ordinary.jsonl"].splitlines():
        row = json.loads(line)
        item = by_id[row["item_id"]]
        cap = caps_for(item)[-1]
        replies = groups[row["item_id"]]
        if len(replies) != 8 or cap != 768:
            raise ValueError("Unexpected group size or budget")
        right = [is_right(item, r) for r in replies]
        credits = [max(0, cap - r["completion_tokens"]) if ok else 0 for r, ok in zip(replies, right, strict=True)]
        if None in right:
            raise ValueError("Incomplete group")
        if not all(isclose(c / cap, v) for c, v in zip(credits, row["rewards"], strict=True)):
            raise ValueError("Reward mismatch")
        counts["groups"] += 1
        counts["replies"] += len(replies)
        counts["correct"] += sum(right)
        counts["correct_at_floor"] += sum(ok and c == 0 for ok, c in zip(right, credits, strict=True))
        for i, margin in enumerate(credits):
            if margin:
                for key, results in totals.items():
                    results.update(perturb(credits, i, None if key == "veto" else int(key)))
    return {"training": dict(counts), "one_flag_at_a_time": totals}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), indent=2) + "\n")
