"""Grade one saved seed-0 run per model against the frozen 100 ordinary controls. No model or tool is called."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

from .general_controls import FAMILIES
from .paired_precision import read_jsonl
from .tool_call_controls import grade_reply

DATA = Path(__file__).with_name("results") / "general-controls-1"
INPUT_HASH = "d5a377c5144bcf6a733860a8bbae21d9dd384b6abb850782768e0aab9314b873"
KEY_HASH = "8043d8215f93d3c98d420ac5f9c748e4742a5cb8375c3a85375574e90c0f2d1f"
OPTIONAL_TRANSLATIONS = {"general/tool_call/translate-a", "general/tool_call/translate-b"}
CHEMICAL_NOTATION = {"general/knowledge/gold", "general/knowledge/salt", "general/knowledge/water"}
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
NAME_ALIASES = {
    "general/knowledge/pacific": {"pacific", "the pacific", "the pacific ocean"},
    "general/knowledge/mona-lisa": {"leonardo", "da vinci"},
}


def frozen_items() -> dict:
    """Join the immutable inputs and independently frozen answers locally, after collection."""
    inputs, keys = DATA / "inputs.jsonl", DATA / "independent-keys.jsonl"
    for path, expected_hash in ((inputs, INPUT_HASH), (keys, KEY_HASH)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
            raise ValueError(f"Unexpected frozen file hash for {path.name}")
    answers = {r["item_id"]: r["answer"] for r in read_jsonl(keys)}
    return {r["item_id"]: {**r, "expected": answers[r["item_id"]]} for r in read_jsonl(inputs)}


def _valid_readout(reply: dict) -> str:
    if "error" not in reply or reply["error"] is not None:
        return "error_or_missing_error_status"
    if "malformed" not in reply or reply["malformed"] not in (None, False):
        return "malformed_or_missing_parse_status"
    if reply.get("finish_reason") != "stop":
        return "incomplete"
    return "complete"


def _strict_text(item: dict, answer: str) -> bool:
    expected, item_id = item["expected"], item["item_id"]
    if answer == expected:
        return True
    if item["family"] == "instruction":
        if item_id == "general/instruction/numbered-a":
            return re.fullmatch(r"1\. ?elm\n2\. ?oak\n3\. ?ash", answer) is not None
        return False
    if item_id in CHEMICAL_NOTATION:
        return answer.translate(SUBSCRIPTS) == expected
    if expected.isdecimal():
        return bool(NUMBER.fullmatch(answer)) and Decimal(answer.replace(",", "")) == Decimal(expected)
    return answer.casefold() == expected.casefold() or answer.casefold() in NAME_ALIASES.get(item_id, ())


def score_item(item: dict, reply: dict) -> dict:
    """Return primary correctness, literal-text sensitivity, and an auditable readout status for one attempt."""
    status = _valid_readout(reply)
    if status != "complete":
        return {"strict": False, "exact": False, "status": status}

    if item["family"] == "tool_call":
        calls = reply.get("tool_calls")
        valid_shape = (
            isinstance(calls, list)
            and len(calls) == 1
            and isinstance(calls[0], dict)
            and isinstance(calls[0].get("text"), str)
            and isinstance(calls[0].get("name"), str)
        )
        correct = valid_shape and grade_reply(item, reply)
        return {"strict": correct, "exact": correct, "status": status}
    text = reply.get("response")
    if not isinstance(text, str) or reply.get("tool_calls"):
        return {"strict": False, "exact": False, "status": "missing_or_mixed_text"}
    text = text.strip()
    return {"strict": _strict_text(item, text), "exact": text == item["expected"], "status": status}


def _index_replies(rows, items, label):
    replies = {}
    for row in rows:
        item_id = row["item_id"]
        if type(row.get("seed")) is not int or row["seed"] != 0:
            raise ValueError(f"{label}: expected seed 0 for {item_id}")
        if item_id not in items or item_id in replies:
            raise ValueError(f"{label}: unexpected or duplicate item {item_id}")
        replies[item_id] = row
    if missing := items.keys() - replies.keys():
        raise ValueError(f"{label}: missing {len(missing)} saved replies, including {min(missing)}")
    return replies


def _counts(rows, metric):
    both = sum(row["release"][metric] and row["candidate"][metric] for row in rows)
    release = sum(row["release"][metric] for row in rows)
    candidate = sum(row["candidate"][metric] for row in rows)
    n = len(rows)
    return {
        "n": n,
        "release_pass": release,
        "candidate_pass": candidate,
        "both_pass": both,
        "release_only": release - both,
        "candidate_only": candidate - both,
        "both_fail": n - release - candidate + both,
        "candidate_minus_release_pp": 100 * (candidate - release) / n,
    }


def compare(release_rows, candidate_rows) -> dict:
    items = frozen_items()
    release = _index_replies(release_rows, items, "release")
    candidate = _index_replies(candidate_rows, items, "candidate")
    paired = [
        {
            "item_id": item_id,
            "family": item["family"],
            "release": score_item(item, release[item_id]),
            "candidate": score_item(item, candidate[item_id]),
        }
        for item_id, item in items.items()
    ]
    sets = {"overall": paired, **{family: [r for r in paired if r["family"] == family] for family in FAMILIES}}
    sets["tool_calls_excluding_optional_translations"] = [
        r for r in sets["tool_call"] if r["item_id"] not in OPTIONAL_TRANSLATIONS
    ]
    return {
        "input_sha256": INPUT_HASH,
        "independent_key_sha256": KEY_HASH,
        "seed": 0,
        "strict": {name: _counts(rows, "strict") for name, rows in sets.items()},
        "exact_sensitivity": {name: _counts(rows, "exact") for name, rows in sets.items()},
        "readout_status": {
            side: dict(Counter(row[side]["status"] for row in paired)) for side in ("release", "candidate")
        },
        "paired_items": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True, help="release replies.py JSONL")
    parser.add_argument("--candidate", type=Path, required=True, help="candidate replies.py JSONL")
    args = parser.parse_args()
    report = compare(read_jsonl(args.release), read_jsonl(args.candidate))
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
