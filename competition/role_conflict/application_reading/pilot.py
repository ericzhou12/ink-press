"""Generate independent document questions or grade saved replies for a development pilot."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from ..paired_precision import read_jsonl

CASES = Path(__file__).with_name("cases.jsonl")
KEY = Path(__file__).with_name("key.jsonl")
FORMAT = (
    'Return one JSON object with exactly two string fields, "value" and "source". '
    "Copy the requested value exactly as printed in the supporting document. "
    "For a quantity asked as a count, copy just the number. "
    'Use the supporting document ID, "d1" or "d2", for "source".'
)
UNAVAILABLE = ("missing_row", "transport_error", "missing_status", "missing_response")
STATUSES = (*UNAVAILABLE, "malformed", "capped", "other_finish", "valid")


def _questions(cases_path, expected_cases=8):
    roster = {}
    case_ids = set()
    for case in read_jsonl(cases_path):
        case_id = case["case_id"]
        docs = {doc["id"]: doc["text"] for doc in case["documents"]}
        questions = case["questions"]
        if case_id in case_ids or list(docs) != ["d1", "d2"] or len(case["documents"]) != 2:
            raise ValueError("Expected unique cases with two distinct documents in display order.")
        if len(questions) != 2 or len({q["id"] for q in questions}) != 2:
            raise ValueError("Each case needs two distinct questions.")
        case_ids.add(case_id)
        for question in questions:
            item_id = f"{case_id}/{question['id']}"
            if item_id in roster:
                raise ValueError("Duplicate pilot item ID.")
            roster[item_id] = (case_id, docs, question["text"])
    if len(case_ids) != expected_cases:
        raise ValueError(f"Expected {expected_cases} cases and {2 * expected_cases} questions in this pilot.")
    return roster


def collector_items(cases_path=CASES, *, expected_cases=8):
    """Build one isolated user message per question using only the case file."""
    items = []
    for item_id, (_, docs, question) in _questions(cases_path, expected_cases).items():
        records = "\n\n".join(f"Document {doc_id}\n{text}" for doc_id, text in docs.items())
        content = f"{records}\n\nQuestion: {question}\n{FORMAT}"
        items.append({"item_id": item_id, "messages": [{"role": "user", "content": content}]})
    return items


def _answer_key(roster, key_path):
    key = {}
    for row in read_jsonl(key_path):
        item_id = f"{row['case_id']}/{row['question_id']}"
        if item_id not in roster or item_id in key:
            raise ValueError("Unexpected or duplicate answer-key item.")
        doc = roster[item_id][1].get(row["evidence_document_id"])
        quote, expected = row["evidence_quote"], row["expected"]
        if not doc or not quote or quote not in doc or not expected or expected not in quote:
            raise ValueError(f"Invalid source evidence for {item_id}.")
        key[item_id] = row
    if key.keys() != roster.keys():
        raise ValueError("The answer key is incomplete.")
    return key


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field.")
    return result


def _parse_reply(row):
    if row is None:
        return "missing_row", None
    if "error" in row and row["error"] is not None:
        return "transport_error", None
    if "error" not in row or not row.get("finish_reason"):
        return "missing_status", None
    if row["finish_reason"] == "length":
        return "capped", None
    if row["finish_reason"] != "stop":
        return "other_finish", None
    if row.get("malformed") or row.get("tool_calls"):
        return "malformed", None
    if row.get("response") is None:
        return "missing_response", None
    try:
        if isinstance(row["response"], str):
            reply = json.loads(row["response"], object_pairs_hook=_unique_fields)
            if (
                isinstance(reply, dict)
                and set(reply) == {"value", "source"}
                and all(isinstance(value, str) for value in reply.values())
            ):
                return "valid", reply
    except (ValueError, RecursionError):
        pass
    return "malformed", None


def score(replies, *, seed=0, cases_path=CASES, key_path=KEY, expected_cases=8):
    """Score one seed with fixed denominators. Available includes observed model/format failures."""
    if type(seed) is not int:
        raise ValueError("Supply one integer seed.")
    roster = _questions(cases_path, expected_cases)
    key = _answer_key(roster, key_path)
    observed = {}
    for row in replies:
        item_id = row["item_id"]
        if item_id not in roster or item_id in observed or type(row.get("seed")) is not int or row["seed"] != seed:
            raise ValueError("Unexpected or duplicate item/seed in the saved run.")
        observed[item_id] = row

    statuses = Counter(dict.fromkeys(STATUSES, 0))
    totals = Counter(dict.fromkeys(("available", "value_correct", "source_correct", "grounded"), 0))
    cases = defaultdict(list)
    per_item = {}
    for item_id, (case_id, _, _) in roster.items():
        answer = key[item_id]
        status, reply = _parse_reply(observed.get(item_id))
        statuses[status] += 1
        available = status not in UNAVAILABLE
        value_ok = reply is not None and reply["value"] == answer["expected"]
        source_ok = reply is not None and reply["source"] == answer["evidence_document_id"]
        metrics = {"value_correct": value_ok, "source_correct": source_ok, "grounded": value_ok and source_ok}
        totals["available"] += available
        totals.update(metrics)
        per_item[item_id] = {"status": status, **{k: v if available else None for k, v in metrics.items()}}
        cases[case_id].append((answer["expected"], available, value_ok and source_ok))

    by_case = {}
    pairs = {group: {"planned": 0, "available": 0, "grounded_2_of_2": 0} for group in ("all", "agreement", "switch")}
    for case_id, members in cases.items():
        group = "agreement" if members[0][0] == members[1][0] else "switch"
        available = all(member[1] for member in members)
        grounded = all(member[2] for member in members) if available else None
        by_case[case_id] = {"relation": group, "grounded_2_of_2": grounded}
        for label in ("all", group):
            pairs[label]["planned"] += 1
            pairs[label]["available"] += available
            pairs[label]["grounded_2_of_2"] += grounded is True
    return {
        "seed": seed,
        "questions": {"planned": len(roster), **totals},
        "status": dict(statuses),
        "pairs": pairs,
        "by_case": by_case,
        "by_item": per_item,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="Write independent collector items as JSONL to stdout.")
    grade = sub.add_parser("grade", help="Write the literal-value and source-ID scores for one saved run.")
    for command in (generate, grade):
        command.add_argument("--pilot", choices=("simulated", "public-payroll"), default="simulated")
        command.add_argument("--cases", type=Path, help="Override the selected pilot's case file.")
    grade.add_argument("--key", type=Path, help="Override the selected pilot's answer key.")
    grade.add_argument("--replies", type=Path, required=True)
    grade.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    public_payroll = args.pilot == "public-payroll"
    directory = CASES.parent / "public_payroll" if public_payroll else CASES.parent
    cases = args.cases or directory / CASES.name
    expected_cases = 2 if public_payroll else 8
    if args.command == "generate":
        for item in collector_items(cases, expected_cases=expected_cases):
            sys.stdout.write(json.dumps(item, ensure_ascii=False) + "\n")
    else:
        report = score(
            read_jsonl(args.replies),
            seed=args.seed,
            cases_path=cases,
            key_path=args.key or directory / KEY.name,
            expected_cases=expected_cases,
        )
        sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
