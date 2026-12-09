"""Recount SEED-STABILITY-1 from its raw replies: each training seed's adapter against the release on the 36
questions of the registered roster, by the rule its design fixed before collection.

Run: python -m competition.state_tracking.seed_recount ROOT --out recount.json   (ROOT holds reference/, replication/)
"""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from random import Random
from statistics import mean

from .generator import generate
from .readout import load

STUDY = Path(__file__).parent / "results" / "seed-stability-1"
ROSTER = ("dev", 6, 81203)  # the split, sets and seed the registered roster draws
ARMS = {"release": "reference", "seed0": "reference", "seed2": "replication", "seed3": "replication"}
SEEDS = ("seed0", "seed2", "seed3")
BUDGET = 768
SAVING_NEEDED = Fraction(1, 5)
NET_LOSS_ALLOWED = 1
DRAWS = 2000


def roster() -> list[dict]:
    """The 36 questions with their answers, redrawn from the generator. Raises when their ids and messages are
    not the committed inputs of the study."""
    items = generate(*ROSTER)
    for item in items:
        item["item_id"] = "ss1-" + item["item_id"]
        item["set_id"] = "ss1-" + item["set_id"]
    sent = load(STUDY / "inputs.jsonl")
    if [(item["item_id"], item["messages"]) for item in items] != [(row["item_id"], row["messages"]) for row in sent]:
        raise ValueError("The redrawn roster is not the committed inputs.jsonl")
    return items


def score(item: dict, reply: dict) -> dict:
    """One reply's grade. It is right when it ended normally, was read as plain text with no tool call and states
    the item's number and nothing else. A right reply earns 1 less its generated tokens over BUDGET."""
    right = (
        reply["error"] is None
        and reply["finish_reason"] == "stop"
        and not reply.get("malformed")
        and not reply.get("tool_calls")
        and isinstance(reply["response"], str)
        and reply["response"].strip() == item["expected"]
    )
    tokens = reply["completion_tokens"]
    return {
        "right": right,
        "tokens": tokens,
        "cut_off": reply["finish_reason"] == "length",
        "credit": max(0.0, 1 - tokens / BUDGET) if right else 0.0,
    }


def arm(items: list[dict], replies: list[dict]) -> dict[str, dict]:
    """By question, the grade of an arm's reply. Raises unless the arm holds one reply at seed 0 for each
    question, in the roster's order."""
    if [(reply["item_id"], reply["seed"]) for reply in replies] != [(item["item_id"], 0) for item in items]:
        raise ValueError("An arm does not hold one reply at seed 0 for each question, in order")
    return {item["item_id"]: score(item, reply) for item, reply in zip(items, replies, strict=True)}


def interval(by_set: dict[str, list[float]]) -> list[float]:
    """Of DRAWS means over whole sets redrawn with replacement by Random(0), sorted, the ones at zero-based
    indices 50 and 1949."""
    names = sorted(by_set)
    rng = Random(0)
    means = sorted(
        mean(value for name in rng.choices(names, k=len(names)) for value in by_set[name]) for _ in range(DRAWS)
    )
    return [means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]]


def total(ids: list[str], grades: dict) -> int:
    return sum(grades[i]["tokens"] for i in ids)


def saving(ids: list[str], release: dict, adapter: dict) -> float | None:
    """One less the adapter's generated tokens over the release's on ``ids``. None on no question."""
    return 1 - total(ids, adapter) / total(ids, release) if ids else None


def describe(grades: dict[str, dict]) -> dict:
    return {
        "right": sum(grade["right"] for grade in grades.values()),
        "cut_off": sum(grade["cut_off"] for grade in grades.values()),
        "mean_tokens": mean(grade["tokens"] for grade in grades.values()),
        "mean_credit": mean(grade["credit"] for grade in grades.values()),
    }


def recount(items: list[dict], replies: dict[str, list[dict]]) -> dict:
    """Every arm's counts, then each training seed against the release with the three conditions of the design:
    at least SAVING_NEEDED fewer generated tokens over all 36 replies, fewer tokens on the questions all four arms
    have right, which must exist, and at most NET_LOSS_ALLOWED fewer right answers than the release. Raises when
    an arm is missing or incomplete."""
    if set(replies) != set(ARMS):
        raise ValueError("The recount needs exactly the four registered arms")
    grades = {name: arm(items, replies[name]) for name in ARMS}
    ids = [item["item_id"] for item in items]
    sets = sorted({item["set_id"] for item in items})
    in_set = {name: [item["item_id"] for item in items if item["set_id"] == name] for name in sets}
    common = [i for i in ids if all(grades[name][i]["right"] for name in ARMS)]
    release = grades["release"]
    seeds = {}
    for name in SEEDS:
        adapter = grades[name]
        change = {s: [adapter[i]["credit"] - release[i]["credit"] for i in in_set[s]] for s in sets}
        net_loss = sum(release[i]["right"] for i in ids) - sum(adapter[i]["right"] for i in ids)
        saved = Fraction(total(ids, release) - total(ids, adapter), total(ids, release))
        failed = [
            reason
            for reason, missed in (
                ("saves under 20% of generated tokens overall", saved < SAVING_NEEDED),
                ("no question is right in all four arms", not common),
                (
                    "no fewer tokens on the questions right in all four arms",
                    bool(common) and total(common, adapter) >= total(common, release),
                ),
                ("more than one fewer right answer than the release", net_loss > NET_LOSS_ALLOWED),
            )
            if missed
        ]
        seeds[name] = {
            "gains": [i for i in ids if adapter[i]["right"] and not release[i]["right"]],
            "losses": [i for i in ids if release[i]["right"] and not adapter[i]["right"]],
            "net_fewer_right": net_loss,
            "token_saving": float(saved),
            "token_saving_all_four_right": saving(common, release, adapter),
            "token_saving_by_set": {s: saving(in_set[s], release, adapter) for s in sets},
            "credit_change": mean(value for values in change.values() for value in values),
            "credit_change_interval": interval(change),
            "failed_conditions": failed,
        }
    return {
        "run": "SEED-STABILITY-1",
        "questions": len(ids),
        "sets": len(sets),
        "arms": {name: describe(grades[name]) for name in ARMS},
        "right_in_all_four": len(common),
        "seeds": seeds,
        "consistent_on_this_sample": not any(seed["failed_conditions"] for seed in seeds.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="the folder that holds reference/ and replication/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: args.root / job / f"{name}.jsonl" for name, job in ARMS.items()}
    report = recount(roster(), {name: load(path) for name, path in paths.items()})
    report["replies_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    args.out.write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
