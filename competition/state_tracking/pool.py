"""Turn sampled replies to the bin items into Halo training rows: one offline-GRPO group per prompt, holding
every complete reply with its reward, or one supervised row per prompt, holding its best reply. The rows of the
last sets go to a validation file, by one rule for both kinds of row.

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
    """One group per item whose complete replies earn at least two different rewards under ``reward``, one of
    REWARDS: the prompt, each reply as a completion and its reward. A group whose replies all earn alike has no
    advantage, and the trainer would drop it. Raises on any other reward name."""
    if reward not in REWARDS:
        raise ValueError(f"the reward is one of {REWARDS}, not {reward!r}")
    rows = []
    for item, whole in zip(items, complete_replies(items, replies).values(), strict=True):
        earned = [credit(item, reply) if reward == "credit" else float(is_right(item, reply)) for reply in whole]
        if len(set(earned)) < 2:
            continue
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


def supervised_rows(items: list[dict], replies: list[dict], reward: str) -> list[dict]:
    """One conversation for each item ``grpo_rows`` makes a group of under ``reward``, so both ways of training
    see the same prompts: the prompt and its right reply with the highest credit, the earlier seed on a tie."""
    trained = {row["item_id"] for row in grpo_rows(items, replies, reward)}
    rows = []
    for item, whole in zip(items, complete_replies(items, replies).values(), strict=True):
        if item["item_id"] not in trained:
            continue
        right = [reply for reply in whole if is_right(item, reply)]
        best = max(right, key=lambda reply: (credit(item, reply), -reply["seed"]))
        rows.append(
            {
                "messages": [*item["messages"], assistant_message(best)],
                "reasoning_effort": REASONING_EFFORT,
                "item_id": item["item_id"],
            }
        )
    return rows


def split_by_set(items: list[dict], rows: list[dict], validation_sets: int) -> tuple[list[dict], list[dict]]:
    """``rows`` as training rows and validation rows: a row is for validation when its item belongs to one of the
    last ``validation_sets`` sets of ``items`` in the order of their ids. The rule reads the items alone, so the
    offline-GRPO rows and the supervised rows of one pool split alike. Raises unless some set is left to train on."""
    sets = sorted({item["set_id"] for item in items})
    if not 0 <= validation_sets < len(sets):
        raise ValueError(f"{validation_sets} validation sets leave none of the {len(sets)} to train on")
    held = set(sets[len(sets) - validation_sets :])
    set_of = {item["item_id"]: item["set_id"] for item in items}
    train = [row for row in rows if set_of[row["item_id"]] not in held]
    return train, [row for row in rows if set_of[row["item_id"]] in held]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reward", choices=REWARDS, default="credit")
    ap.add_argument("--supervised", action="store_true", help="write the supervised comparison's rows")
    ap.add_argument("--validation-sets", type=int, default=0, help="how many of the last sets go to OUT.validation")
    a = ap.parse_args()
    items, replies = load(a.items), load(a.replies)
    rows = supervised_rows(items, replies, a.reward) if a.supervised else grpo_rows(items, replies, a.reward)
    train, validation = split_by_set(items, rows, a.validation_sets)
    files = {a.out: train} | ({f"{a.out}.validation": validation} if a.validation_sets else {})
    for path, part in files.items():
        with open(path, "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in part)
        sys.stdout.write(f"{len(part)} rows -> {path}\n")
    sys.stdout.write(f"{len(rows)} of {len(items)} items have replies that earn two different rewards\n")


if __name__ == "__main__":
    main()
