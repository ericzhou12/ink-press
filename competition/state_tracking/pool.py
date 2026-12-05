"""Turn sampled replies to the bin items into Halo training rows: one offline-GRPO group per prompt, holding
every complete reply with its reward, or one supervised row per prompt, holding its best reply.

Run: python -m competition.state_tracking.pool --items items.jsonl --replies replies.jsonl --out rows.jsonl
Add --reward correct for the plain 0 or 1, or --supervised for the rows of the supervised comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from .budgets import credit
from .evaluate import REASONING_EFFORT
from .readout import grade, is_right, load

REWARDS = ("credit", "correct")  # the token credit of budgets.py, or 1 for a right reply and 0 for a wrong one


def complete_replies(items: list[dict], replies: list[dict]) -> dict[str, list[dict]]:
    """Per item, in seed order, its replies that are a whole turn: answered, ended normally and not empty. A reply
    cut off at the token limit has no end to learn from and is left out. Raises as ``readout.grade`` does."""
    grade(items, replies)
    whole = defaultdict(list)
    for reply in sorted(replies, key=lambda reply: reply["seed"]):
        if not reply.get("error") and reply.get("finish_reason") == "stop" and (reply.get("response") or "").strip():
            whole[reply["item_id"]].append(reply)
    return {item["item_id"]: whole[item["item_id"]] for item in items}


def assistant_message(reply: dict) -> dict:
    """``reply`` as the release's chat template reads a model turn: its reasoning, where it has any, and its text."""
    message = {"role": "assistant", "content": reply["response"]}
    if reply.get("reasoning"):
        message["reasoning_content"] = reply["reasoning"]
    return message


def grpo_rows(items: list[dict], replies: list[dict], reward: str) -> list[dict]:
    """One group per item that has at least two complete replies: the prompt, each reply as a completion and its
    reward under ``reward``, one of REWARDS. Raises on any other reward name."""
    if reward not in REWARDS:
        raise ValueError(f"the reward is one of {REWARDS}, not {reward!r}")
    rows = []
    for item, whole in zip(items, complete_replies(items, replies).values(), strict=True):
        if len(whole) < 2:
            continue
        earned = [credit(item, reply) if reward == "credit" else float(is_right(item, reply)) for reply in whole]
        rows.append(
            {
                "prompt": item["messages"],
                "completions": [[assistant_message(reply)] for reply in whole],
                "rewards": earned,
                "reasoning_effort": REASONING_EFFORT,
                "item_id": item["item_id"],
            }
        )
    return rows


def supervised_rows(items: list[dict], replies: list[dict]) -> list[dict]:
    """One conversation per item that has a right reply: the prompt and the right reply with the highest credit,
    the earlier seed on a tie."""
    rows = []
    for item, whole in zip(items, complete_replies(items, replies).values(), strict=True):
        right = [reply for reply in whole if is_right(item, reply)]
        if not right:
            continue
        best = max(right, key=lambda reply: (credit(item, reply), -reply["seed"]))
        rows.append(
            {
                "messages": [*item["messages"], assistant_message(best)],
                "reasoning_effort": REASONING_EFFORT,
                "item_id": item["item_id"],
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward", choices=REWARDS, default="credit")
    ap.add_argument("--supervised", action="store_true", help="write the supervised comparison's rows")
    a = ap.parse_args()
    items, replies = load(a.items), load(a.replies)
    rows = supervised_rows(items, replies) if a.supervised else grpo_rows(items, replies, a.reward)
    with open(a.out, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    trainable = sum(len(set(row["rewards"])) >= 2 for row in rows) if not a.supervised else len(rows)
    sys.stdout.write(f"{len(rows)} rows from {len(items)} items -> {a.out} ({trainable} that train)\n")


if __name__ == "__main__":
    main()
