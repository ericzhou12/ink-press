"""Explain an independently graded IFEVAL-1 result using the two final-field exports.

python -BS -m competition.state_tracking.ifeval_pairs READOUT_JSON
Reads no answer roster. It checks the arithmetic and finish metadata, not the checker's labels.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

from .gym_transfer_worker import unique_object
from .panel_receipt import FIELDS
from .panel_worker import ARMS, IFEVAL, requests

ROOT = Path(__file__).parent / "results/ifeval-1"
REVISION = "3767e4432e2d0c8268b9de2754192256badfc1e9"
KINDS = ("normal", "cut_off", "malformed")
# Frozen counts in results/ifeval-1/design.md. No individual prompt rules or answer keys.
INSTRUCTIONS = {
    "detectable_format": 27,
    "keywords": 25,
    "length_constraints": 21,
    "change_case": 13,
    "startend": 11,
    "punctuation": 9,
    "combination": 6,
    "detectable_content": 5,
    "language": 4,
}


def parse(blob):
    return json.loads(blob, object_pairs_hook=unique_object)


def status(row):
    if row["finish_reason"] == "length":
        return "cut_off"
    if row["malformed"] or row["response"] is None:
        return "malformed"
    return "normal"


def check_arm(ids, rows, reported):
    if [r["item_id"] for r in rows] != ids:
        raise ValueError("Unexpected prompt identities or order")
    for r in rows:
        if set(r) != {*FIELDS, "malformed"} or r["error"] is not None or type(r["malformed"]) is not bool:
            raise ValueError("Unexpected handoff fields or failed request")
        if (
            type(r["seed"]) is not int
            or r["seed"] != 0
            or type(r["prompt_tokens"]) is not int
            or r["prompt_tokens"] < 1
        ):
            raise ValueError("Seed or prompt length mismatch")
        if r["response"] is not None and not isinstance(r["response"], str):
            raise ValueError("Invalid response type")
        n = r["completion_tokens"]
        if type(n) is not int or not 1 <= n <= IFEVAL.cap or r["finish_reason"] not in ("length", "stop"):
            raise ValueError("Invalid completion metadata")
        if r["finish_reason"] == "length" and n != IFEVAL.cap:
            raise ValueError("Unexpected cutoff")
    counts = Counter(map(status, rows))
    words = [len(r["response"].split()) for r in rows if status(r) == "normal"]
    met = reported["met"]
    if type(met) is not int or not 0 <= met <= len(words):
        raise ValueError("Impossible number of prompts met")
    expected = {"met": met, "missed": len(words) - met, "error": 0, **{k: counts[k] for k in KINDS[1:]}}
    if reported["by_status"] != expected or reported["mean_visible_words"] != (mean(words) if words else None):
        raise ValueError("Status totals or visible word counts disagree")
    if reported["mean_generated_tokens"] != mean(r["completion_tokens"] for r in rows):
        raise ValueError("Token counts disagree")
    return {r["item_id"]: r for r in rows}


def compare(ids, first, second, report):
    if report["problems"] != [] or report["pairs"] != IFEVAL.count or report["prompts"] != IFEVAL.count:
        raise ValueError("Require a complete independent readout")
    a, b = (check_arm(ids, rows, report[key]) for rows, key in ((first, "first"), (second, "second")))
    if any(a[i]["prompt_tokens"] != b[i]["prompt_tokens"] for i in ids):
        raise ValueError("Prompt lengths differ")
    losses, gains = (set(report[k]) for k in ("only_first_met", "only_second_met"))
    if sorted(losses) != report["only_first_met"] or sorted(gains) != report["only_second_met"]:
        raise ValueError("Unexpected order or duplicate discordant ID")
    if gains & losses or not (gains | losses) <= a.keys():
        raise ValueError("Conflicting or unknown discordant ID")
    if any(status(a[i]) != "normal" for i in losses) or any(status(b[i]) != "normal" for i in gains):
        raise ValueError("Only normal replies can pass")
    common = [i for i in ids if status(a[i]) == status(b[i]) == "normal"]
    shared = report["first"]["met"] - len(losses)
    if shared != report["second"]["met"] - len(gains) or not 0 <= shared <= len(set(common) - gains - losses):
        raise ValueError("Inconsistent joint pass count")

    delta = len(gains) - len(losses)
    expected = "harm flagged" if delta <= -8 else "inconclusive" if delta <= -4 else "no loss seen"
    changes = [int(i in gains) - int(i in losses) for i in sorted(ids)]
    rng = Random(0)
    draws = sorted(sum(rng.choices(changes, k=80)) / 80 for _ in range(2000))
    gap = {"difference": delta / 80, "interval": [draws[50], draws[1949]]}
    if report["met_difference"] != gap or report["verdict"] != expected:
        raise ValueError("Difference, interval or verdict disagrees")

    by_reason = {}
    for kind in KINDS:
        gained = sum(status(a[i]) == kind for i in gains)
        lost = sum(status(b[i]) == kind for i in losses)
        by_reason[kind] = {"gained": gained, "lost": lost, "net": gained - lost}
    lengths = {}
    changes_by_field = []
    for field, measure in (
        ("visible_words", lambda r: len(r["response"].split())),
        ("generated_tokens", lambda r: r["completion_tokens"]),
    ):
        changes = [measure(b[i]) - measure(a[i]) for i in common]
        changes_by_field.append(changes)
        lengths[field] = {
            "release_total": sum(measure(a[i]) for i in common),
            "grpo_total": sum(measure(b[i]) for i in common),
            "shorter": sum(x < 0 for x in changes),
            "tied": changes.count(0),
            "longer": sum(x > 0 for x in changes),
        }
    # Marginal counts alone cannot show if the same reply got shorter on both measures.
    words, tokens = changes_by_field
    lengths["fewer_tokens_without_fewer_words"] = sum(t < 0 and w >= 0 for w, t in zip(words, tokens, strict=True))
    return {
        "prompts": len(ids),
        "both_met": shared,
        "neither_met": len(ids) - shared - len(gains) - len(losses),
        "by_failing_reply": by_reason,
        "both_normal": {"pairs": len(common), **lengths},
        "grpo_minus_release": gap,
        "original_verdict": expected,
    }


def check_instructions(result):
    """Check the secondary instruction table without reapplying any checker to model text."""
    groups = result["by_family"]
    if type(groups) is not dict or groups.keys() != INSTRUCTIONS.keys():
        raise ValueError("Instruction families differ from the registered panel")
    total = 0
    for name, expected in INSTRUCTIONS.items():
        counts = groups[name]
        if (
            type(counts) is not dict
            or counts.keys() != {"asked", "followed"}
            or any(type(n) is not int for n in counts.values())
            or counts["asked"] != expected
            or not 0 <= counts["followed"] <= expected
        ):
            raise ValueError("Invalid instruction family counts")
        total += counts["followed"]
    asked = sum(INSTRUCTIONS.values())
    if (
        type(result["instructions_asked"]) is not int
        or result["instructions_asked"] != asked
        or type(result["instructions_followed"]) is not int
        or result["instructions_followed"] != total
    ):
        raise ValueError("Instruction totals disagree with family counts")
    # Every prompt has at least one rule. Passing requires all of them, and a miss
    # requires at least one failed rule. Cutoffs and malformed replies follow none.
    met = result["met"]
    if total < met or asked - total < IFEVAL.count - met or (not met and not result["by_status"]["missed"] and total):
        raise ValueError("Instruction counts inconsistent with prompt outcomes")


def audit(root, report):
    ids = requests(IFEVAL, (root / "inputs.jsonl").read_bytes())
    receipt = parse((root / "receipt.json").read_bytes())
    for name, expected in (
        ("pairs", 80),
        ("panel", IFEVAL.label),
        ("inputs_sha256", IFEVAL.digest),
        ("revision", REVISION),
    ):
        if receipt[name] != expected:
            raise ValueError("Unexpected collection receipt")
    arms = []
    for name in ARMS:
        path = root / "grader" / f"{name}.jsonl"
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != receipt["grader_sha256"][path.name]:
            raise ValueError("Changed grading export")
        arms.append([parse(line) for line in blob.splitlines()])
    result = compare(ids, *arms, report)
    for key in ("first", "second"):
        check_instructions(report[key])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("readout", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(ROOT, parse(args.readout.read_bytes())), indent=2, allow_nan=False) + "\n")
