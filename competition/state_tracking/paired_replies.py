"""The recorded development replies of the headline run: every question with the release's and the adapter's
reply at each sampling seed, and each model's headline as the run's audit holds it.
"""

import json
from pathlib import Path

from .readout import is_right, load

RUN = Path(__file__).parent / "results" / "paired-dev-1"
ARMS = ("release", "adapter")


def summary() -> dict:
    """The headline of each arm, as the audit of the run holds it."""
    pooled = json.loads((RUN / "audit.json").read_text())["pooled"]
    return {
        arm: {
            "right": pooled[arm]["right_count"],
            "tokens": pooled[arm]["mean_generated_tokens"],
            "seconds": pooled[arm]["mean_seconds"],
            "credit": pooled[arm]["mean_credit"],
        }
        for arm in ARMS
    }


def questions() -> list[dict]:
    """Every development question with both arms' replies at each sampling seed. Raises ValueError when an arm
    does not hold one reply for each question and seed, or when the right answers do not add up to the audit's."""
    items = load(str(RUN / "release" / "items.jsonl"))
    replies = {arm: {(r["item_id"], r["seed"]): r for r in load(str(RUN / arm / "replies.jsonl"))} for arm in ARMS}
    seeds = sorted({seed for _, seed in replies["release"]})
    wanted = {(item["item_id"], seed) for item in items for seed in seeds}
    if any(set(replies[arm]) != wanted for arm in ARMS):
        raise ValueError("an arm does not hold one reply for each question and seed")
    rows = []
    for item in items:
        by_seed = {}
        for seed in seeds:
            by_seed[str(seed)] = {}
            for arm in ARMS:
                reply = replies[arm][item["item_id"], seed]
                by_seed[str(seed)][arm] = {
                    "answer": reply["response"],
                    "right": bool(is_right(item, reply)),
                    "cut_off": reply["finish_reason"] == "length",
                    "tokens": reply["completion_tokens"],
                    "seconds": reply["seconds"],
                    "reasoning": reply["reasoning"] or "",
                }
        rows.append(
            {
                "label": f"Set {int(item['set_id'].rsplit('-', 1)[1]) + 1}",
                "depth": item["depth"],
                "question": item["messages"][-1]["content"],
                "expected": item["expected"],
                "replies": by_seed,
            }
        )
    headline = summary()
    for arm in ARMS:
        right = sum(reply[arm]["right"] for row in rows for reply in row["replies"].values())
        if right != headline[arm]["right"]:
            raise ValueError(f"the {arm} replies hold {right} right answers, not the audit's {headline[arm]['right']}")
    return rows
