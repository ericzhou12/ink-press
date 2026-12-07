"""Prepare the three RANK-DIRECTION-1 training inputs without training or model calls.

python -m competition.state_tracking.rank_direction --out NEW_DIRECTORY
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import correlation, mean

from .pool import complete_replies, grpo_rows, split_by_set
from .readout import is_right, load
from .shuffle_reward import POOL, quantile_scores

ARMS = ("ordinary", "permuted", "reversed")
TIMEOUTS = {"ordinary": 10000, "permuted": 11800, "reversed": 13600}
TRAIN_SEED = 2
RECIPE = Path(__file__).with_name("inkling2-mini-offline-grpo-lora.yaml")
RECIPE_SHA = "003b08ccea0be58520073e747dee6ac59428aca1800887b42c179673c58409e8"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def assign(uid, replies, right, rewards):
    """A donor index is the location from which a target completion receives its reward."""
    original = list(range(len(replies)))
    permuted, reverse = original.copy(), original.copy()

    def key(i):
        return digest(f"rank-direction-1/0/{uid}/{replies[i]['seed']}".encode())

    for target, donor in zip(right, sorted(right, key=key), strict=True):
        permuted[target] = donor
    shortest_first = sorted(right, key=lambda i: (replies[i]["completion_tokens"], replies[i]["seed"]))
    lowest_first = sorted(right, key=lambda i: (rewards[i], replies[i]["seed"]))
    for target, donor in zip(shortest_first, lowest_first, strict=True):
        reverse[target] = donor
    return {"ordinary": original, "permuted": permuted, "reversed": reverse}


def diagnostics(groups):
    lengths, advantages = [], []
    for sizes, scores, right in groups:
        for values, dest in ((sizes, lengths), (scores, advantages)):
            center = mean(values[i] for i in right)
            dest.extend(values[i] - center for i in right)
    pairs = [(n, a) for sizes, scores, _ in groups for n, a in zip(sizes, scores, strict=True)]
    return {
        "groups": len(groups),
        "within_question_correct_length_advantage_r": correlation(lengths, advantages),
        "mean_advantage": mean(a for _, a in pairs),
        "hosted_token_weighted_mean_advantage": sum(n * a for n, a in pairs) / sum(n for n, _ in pairs),
    }


def prepare():
    if digest(RECIPE.read_bytes()) != RECIPE_SHA:
        raise ValueError("Training recipe changed")
    manifest = json.loads((POOL / "manifest.json").read_text())
    for name in ("train_items.jsonl", "replies.jsonl"):
        if digest((POOL / name).read_bytes()) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Changed training source {name}")
    items, replies = load(POOL / "train_items.jsonl"), load(POOL / "replies.jsonl")
    train, valid = split_by_set(items, grpo_rows(items, replies, "credit"), validation_sets=3)
    checks = manifest["rows_built"]["grpo"]["sha256"]
    if (
        digest(encoded(train)) != checks["grpo_rows.jsonl"]
        or digest(encoded(valid)) != checks["grpo_rows.jsonl.validation"]
    ):
        raise ValueError("Training or validation rows changed")
    questions = {item["item_id"]: item for item in items}
    whole = complete_replies(items, replies)
    rows = {name: [] for name in ARMS}
    all_groups = {name: [] for name in ARMS}
    clean, mappings = [], []
    tied = split_ties = fixed_wrong = 0
    for row in train:
        uid, rewards = row["item_id"], row["rewards"]
        group = whole[uid]
        right = [i for i, reply in enumerate(group) if is_right(questions[uid], reply)]
        sizes = [r["completion_tokens"] for r in group]
        donors = assign(uid, group, right, rewards)
        mappings.append({"item_id": uid, **donors})
        fixed_wrong += len(group) - len(right)
        clean.append(len(right) == len(group) and min(rewards) > 0 and len(set(rewards)) == len(group))
        tied += len({sizes[i] for i in right}) < len(right)
        for arm, order in donors.items():
            values = [rewards[i] for i in order]
            if sorted(values) != sorted(rewards) or any(i != j for i, j in enumerate(order) if i not in right):
                raise ValueError("Reward multiset or incorrect reply changed")
            rows[arm].append(row | {"rewards": values})
            all_groups[arm].append((sizes, quantile_scores(values), right))
        rev = rows["reversed"][-1]["rewards"]
        split_ties += any(sizes[i] == sizes[j] and rev[i] != rev[j] for i in right for j in right)
        if any(sizes[i] < sizes[j] and rev[i] > rev[j] for i in right for j in right):
            raise ValueError("Reversed rewards are not monotone in length")
        if clean[-1]:
            a, b = (all_groups[name][-1][1] for name in ("ordinary", "reversed"))
            if any(abs(x + y) > 1e-12 for x, y in zip(a, b, strict=True)):
                raise ValueError("Sign inversion failed on a distinct-rank group")
    files = {f"{arm}.jsonl": encoded(rows[arm]) for arm in ARMS}
    files["validation.jsonl"] = encoded(valid)
    files["donors.jsonl"] = encoded(mappings)
    audit = {
        "sha256": {name: digest(data) for name, data in files.items()},
        "training_seed": TRAIN_SEED,
        "recipe_sha256": RECIPE_SHA,
        "fixed_incorrect_replies": fixed_wrong,
        "equal_length_groups": tied,
        "reversed_split_ties_groups": split_ties,
        "all": {k: diagnostics(groups) for k, groups in all_groups.items()},
        "distinct_positive_all_correct": {
            k: diagnostics([g for g, keep in zip(groups, clean, strict=True) if keep])
            for k, groups in all_groups.items()
        },
    }
    return files, audit


def build(out: Path):
    files, audit = prepare()
    out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
