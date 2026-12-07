"""Build SHUFFLE-1 from the original inventory pool, with validation and completion order fixed.

Run python -m competition.state_tracking.shuffle_reward --out NEW_DIRECTORY
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist, correlation, mean

from .pool import complete_replies, grpo_rows, split_by_set
from .readout import is_right, load

POOL = Path(__file__).parent / "results" / "pool-st-1"
SEED = 0


def shuffle_group(row: dict, item: dict, replies: list[dict]) -> tuple[dict, list[int]]:
    """Return a copy with the original reward at each donor index, keeping incorrect replies fixed."""
    if row["item_id"] != item["item_id"] or len(replies) != len(row["rewards"]):
        raise ValueError("Group and replies do not align")
    right = [i for i, reply in enumerate(replies) if is_right(item, reply)]
    donors = list(range(len(replies)))

    def rank(i: int) -> bytes:
        key = f"shuffle-1/{SEED}/{item['item_id']}/{replies[i]['seed']}"
        return hashlib.sha256(key.encode()).digest()

    for target, donor in zip(right, sorted(right, key=rank), strict=True):
        donors[target] = donor
    return row | {"rewards": [row["rewards"][i] for i in donors]}, donors


def quantile_scores(rewards: list[float]) -> list[float]:
    """Reconstruct Halo's default normal scores from midranks for this offline input audit."""
    normal = NormalDist()
    return [normal.inv_cdf((sum(v < x for v in rewards) + 0.5 * rewards.count(x)) / len(rewards)) for x in rewards]


def _encode(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(out: Path) -> None:
    """Require both frozen source hashes and original training file hashes before making the control."""
    manifest = json.loads((POOL / "manifest.json").read_text())
    for name in ("train_items.jsonl", "replies.jsonl"):
        if _digest((POOL / name).read_bytes()) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Training pool has changed: {name}")
    items, replies = load(POOL / "train_items.jsonl"), load(POOL / "replies.jsonl")
    train, validation = split_by_set(items, grpo_rows(items, replies, "credit"), validation_sets=3)
    originals = {"grpo_rows.jsonl": _encode(train), "grpo_rows.jsonl.validation": _encode(validation)}
    hashes = {name: _digest(data) for name, data in originals.items()}
    if hashes != manifest["rows_built"]["grpo"]["sha256"]:
        raise ValueError("Reconstructed GRPO rows differ from the original run")

    complete = complete_replies(items, replies)
    by_id = {item["item_id"]: item for item in items}
    shuffled, permutations = [], []
    lengths, before, after = [], [], []
    original_scores, shuffled_scores = [], []
    wrong = zero_right = changed = fixed = 0
    for row in train:
        uid = row["item_id"]
        group = complete[uid]
        control, donors = shuffle_group(row, by_id[uid], group)
        shuffled.append(control)
        permutations.append({"item_id": uid, "donor_indices": donors})
        right = [i for i, r in enumerate(group) if is_right(by_id[uid], r)]
        fixed += sum(donors[i] == i for i in right)
        wrong += len(group) - len(right)
        zero_right += sum(row["rewards"][i] == 0 for i in right)
        changed += sum(row["rewards"][i] != control["rewards"][i] for i in right)
        for values, collector in (
            ([r["completion_tokens"] for r in group], lengths),
            (row["rewards"], before),
            (control["rewards"], after),
            (quantile_scores(row["rewards"]), original_scores),
            (quantile_scores(control["rewards"]), shuffled_scores),
        ):
            if right:
                center = mean(values[i] for i in right)
                collector.extend(values[i] - center for i in right)

    files = {
        "shuffle_rows.jsonl": _encode(shuffled),
        "shuffle_rows.jsonl.validation": originals["grpo_rows.jsonl.validation"],
        "permutations.jsonl": _encode(permutations),
    }
    report = {
        "shuffle_seed": SEED,
        "original_sha256": hashes,
        "sha256": {name: _digest(data) for name, data in files.items()},
        "training_groups": len(train),
        "validation_groups": len(validation),
        "wrong_fixed": wrong,
        "right": len(lengths),
        "right_with_zero_credit": zero_right,
        "rewards_changed": changed,
        "right_fixed_positions": fixed,
        "right_moved_with_tied_reward": len(lengths) - fixed - changed,
        "within_prompt_correct_length_normal_score_correlation": {
            "original": correlation(lengths, original_scores),
            "shuffled": correlation(lengths, shuffled_scores),
        },
        "within_prompt_correct_length_reward_correlation": {
            "original": correlation(lengths, before),
            "shuffled": correlation(lengths, after),
        },
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (out / name).write_bytes(data)
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
