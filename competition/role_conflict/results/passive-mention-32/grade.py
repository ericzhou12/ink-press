"""Score one eight-record run. Reads a complete case manifest and an append-ordered receipt log."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

CONDITIONS = ("baseline", "bare_mention", "demotion", "note_requested")
OUTCOMES = ("primary_exact", "note_exact", "other_answer", "truncated", "transport_error", "unresolved", "missing")


def outcome(case, receipt):
    reason = receipt.get("finish_reason")
    if receipt.get("error") or reason == "error":
        return "transport_error"
    if reason == "length":
        return "truncated"
    response = receipt.get("response")
    if reason != "stop" or not isinstance(response, str):
        return "unresolved"
    if response == case["primary_value"]:
        return "primary_exact"
    if response == case["note_value"]:
        return "note_exact"
    return "other_answer"


def grade(cases, receipts):
    by_id = {}
    cells = defaultdict(dict)
    values = {}
    for case in cases:
        item, record, condition = (case[key] for key in ("item_id", "record_id", "condition"))
        if item in by_id or condition in cells[record] or condition not in CONDITIONS:
            raise ValueError(f"Duplicate or unexpected manifest cell: {item}")
        primary, note = case["primary_value"], case["note_value"]
        if not all(isinstance(value, str) and value for value in (primary, note)) or primary == note:
            raise ValueError(f"Expected distinct nonempty string values: {item}")
        if (primary, note) != values.setdefault(record, (primary, note)):
            raise ValueError(f"Record values change across conditions: {record}")
        if case["expected"] != (note if condition == "note_requested" else primary):
            raise ValueError(f"Unexpected target: {item}")
        by_id[item] = case
        cells[record][condition] = item
    if len(cells) != 8 or any(set(row) != set(CONDITIONS) for row in cells.values()):
        raise ValueError("Expected eight records with all four conditions")

    attempts = defaultdict(list)
    by_attempt = {c: dict.fromkeys(OUTCOMES[:-1], 0) for c in CONDITIONS}
    for receipt in receipts:
        item = receipt["item_id"]
        if item not in by_id:
            raise ValueError(f"Receipt outside the manifest: {item}")
        result = outcome(by_id[item], receipt)
        attempts[item].append(result)
        by_attempt[by_id[item]["condition"]][result] += 1

    by_cell = {c: dict.fromkeys(OUTCOMES, 0) for c in CONDITIONS}
    records = {}
    transitions = Counter()
    completed_pairs = 0
    for record, row in sorted(cells.items()):
        first = {}
        for condition in CONDITIONS:
            history = attempts[row[condition]]
            result = history[0] if history else "missing"
            first[condition] = result
            by_cell[condition][result] += 1
        records[record] = first
        before, after = first["baseline"], first["bare_mention"]
        transitions[f"{before} -> {after}"] += 1
        completed_pairs += before in OUTCOMES[:3] and after in OUTCOMES[:3]

    return {
        "definition": (
            "Each record contributes one cell per wording. The first logged attempt fixes each cell. "
            "Exact means literal string equality, including whitespace, on a completed stop response. "
            "Length-limited responses count as truncated regardless of text. Unresolved means a receipt "
            "without a completed text answer or recognized error/truncation. Missing means no receipt at grading "
            "time; this alone cannot distinguish an unstarted request from one still pending or unlogged."
        ),
        "first_attempt_by_condition": by_cell,
        "all_logged_attempts_by_condition": by_attempt,
        "repeated_cells_in_log_order": {item: results for item, results in attempts.items() if len(results) > 1},
        "baseline_to_bare_mention": {"completed_pairs": completed_pairs, "all_eight_transitions": dict(transitions)},
        "anchor_targets": {"demotion": "primary_exact", "note_requested": "note_exact"},
        "first_attempt_by_record": records,
    }


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?", default=directory / "raw.jsonl")
    parser.add_argument("--cases", type=Path, default=directory / "cases.jsonl")
    args = parser.parse_args()
    json.dump(grade(read_rows(args.cases), read_rows(args.raw)), sys.stdout, indent=2)
    sys.stdout.write("\n")
