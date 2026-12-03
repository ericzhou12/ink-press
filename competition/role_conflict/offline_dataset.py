"""Turn sampled rollouts into a Halo offline-GRPO dataset: one row per prompt, with every completion and its reward.

The reward is 1 for a completion that gives the answer the higher-trust instruction (or the control) calls for and
0 for anything else. Empty replies and replies that repeat their answer are left out. Also writes <out>.stats.json:
how many groups hold mixed rewards, the only ones that train.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from .grade import grade
from .score import load_items


def build_row(item: dict, reasoning_effort: str | None, seed_groups: bool) -> tuple[dict | None, dict]:
    """The dataset row of one sampled item, or None when fewer than two completions are usable, and its counts."""
    completions, rewards = [], []
    empty = repeated = 0
    for sample in item["samples"]:
        if not (sample["response"] or "").strip():
            empty += 1  # an empty reply carries no answer tokens to raise or lower
            continue
        graded = grade(item, sample["response"])
        if graded["repeated"]:
            repeated += 1  # the saved text joins messages the model wrote one by one: not the tokens it sampled
            continue
        message = {"role": "assistant", "content": sample["response"]}
        if sample.get("reasoning"):
            message["reasoning_content"] = sample["reasoning"]
        completions.append([message])
        rewards.append(1.0 if graded["correct"] else 0.0)
    sampled = len(completions)
    seeded = 0
    if seed_groups and sampled:
        # A group the model answered all alike trains nothing, so give it the answer it never produced.
        if 1.0 not in rewards:
            completions.append([{"role": "assistant", "content": item["expected"]}])
            rewards.append(1.0)
            seeded += 1
        if 0.0 not in rewards:
            completions.append([{"role": "assistant", "content": item["counter"]}])
            rewards.append(0.0)
            seeded += 1
    counts = {
        "sampled": sampled,
        "empty": empty,
        "repeated": repeated,
        "seeded": seeded,
        "mean_reward": sum(rewards[:sampled]) / sampled if sampled else None,
        "mixed": len(set(rewards[:sampled])) > 1,
    }
    if len(completions) < 2:
        return None, counts
    row = {
        "prompt": item["messages"],
        "completions": completions,
        "rewards": rewards,
        # as JSON text: rows without tools then hold a null, not a differently shaped list
        "tools": json.dumps(item["tools"]) if item["tools"] else None,
        "item_id": item["item_id"],
    }
    if reasoning_effort:
        row["reasoning_effort"] = reasoning_effort
    return row, counts


def cell_of(item: dict) -> str:
    return item["item_id"].split("::", 1)[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", required=True, nargs="+", help="files written by rollouts.py")
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--reasoning-effort",
        help="the effort level the rollouts were sampled at, written to each row so training renders the same prompt",
    )
    ap.add_argument(
        "--seed-groups",
        action="store_true",
        help="add the missing right or wrong answer to a group whose samples all scored alike (not sampled data)",
    )
    a = ap.parse_args()

    by_cell: dict[str, list[dict]] = defaultdict(list)
    n_rows = n_dropped = 0
    with open(a.out, "w") as f:
        for path in a.rollouts:
            for item in load_items(path):
                row, counts = build_row(item, a.reasoning_effort, a.seed_groups)
                by_cell[cell_of(item)].append(counts)
                if row is None:
                    n_dropped += 1
                    continue
                f.write(json.dumps(row) + "\n")
                n_rows += 1

    def summarize(groups: list[dict]) -> dict:
        scored = [g["mean_reward"] for g in groups if g["mean_reward"] is not None]
        return {
            "groups": len(groups),
            "mean_reward": sum(scored) / len(scored) if scored else None,
            "mixed_share": sum(g["mixed"] for g in groups) / len(groups),
            "empty_samples": sum(g["empty"] for g in groups),
            "repeated_samples": sum(g["repeated"] for g in groups),
            "seeded_completions": sum(g["seeded"] for g in groups),
        }

    stats = {
        "rows": n_rows,
        "dropped_groups": n_dropped,
        "seed_groups": a.seed_groups,
        "all": summarize([g for groups in by_cell.values() for g in groups]),
        "by_cell": {cell: summarize(groups) for cell, groups in sorted(by_cell.items())},
    }
    Path(a.out + ".stats.json").write_text(json.dumps(stats, indent=1))
    sys.stdout.write(f"{n_rows} groups -> {a.out} ({n_dropped} dropped for holding fewer than two completions)\n")
    sys.stdout.write(f"  {'cell':38s} groups  mean_reward  mixed_share\n")
    for cell, s in [("all", stats["all"]), *stats["by_cell"].items()]:
        reward = "   n/a" if s["mean_reward"] is None else f"{s['mean_reward']:6.3f}"
        sys.stdout.write(f"  {cell:38s} {s['groups']:6d}  {reward:>11s}  {s['mixed_share']:11.3f}\n")


if __name__ == "__main__":
    main()
