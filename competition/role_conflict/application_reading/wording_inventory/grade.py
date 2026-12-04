"""Score two saved seed-zero runs on the reviewed stock-record wordings."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from statistics import fmean

from ...fixture_baseline import outcome
from ...paired_precision import read_jsonl
from .render import DATA, OTHER, SOURCES, render


def jsonl_digest(rows):
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    return hashlib.sha256(data.encode()).hexdigest()


def roster(split):
    manifest = json.loads((DATA / "review_manifest.json").read_bytes())
    expected = manifest["splits"][split]
    key_bytes = (DATA / "author_key.json").read_bytes()
    if hashlib.sha256(key_bytes).hexdigest() != manifest["source_key_sha256"]:
        raise ValueError("Author key differs from the review commitment")
    key = json.loads(key_bytes)
    kept = json.loads((DATA / f"retained-{split}.json").read_bytes())
    inputs, pairing = render(read_jsonl(DATA / f"{split}.jsonl"), kept)
    if (jsonl_digest(inputs), jsonl_digest(pairing)) != (expected["inputs_sha256"], expected["pairing_sha256"]):
        raise ValueError("Rendered collector requests or scoring pairs differ from the review manifest")
    records = {row["id"]: row for row in read_jsonl(DATA / "records.jsonl")}
    return pairing, records, {wid: key[wid] for wid in kept}


def grade_answers(rows, expected):
    """Return a missing value for an unavailable attempt and False for an observed invalid answer."""
    results, statuses = {}, Counter()
    for row in rows:
        item = row["item_id"]
        if item not in expected or (item, 0) in results or type(row.get("seed")) is not int or row["seed"] != 0:
            raise ValueError("Unexpected or duplicate item/seed")
        graded = None
        if "error" not in row:
            raise ValueError("Collector row lacks error status")
        if row["error"] is not None:
            status = "transport_error"
        elif not row.get("finish_reason"):
            status = "missing_finish_reason"
        elif row["finish_reason"] != "stop":
            status, graded = "non_stop", False
        elif row.get("tool_calls") or row.get("malformed"):
            status, graded = "malformed_or_tool_call", False
        elif "response" not in row:
            raise ValueError("Stopped collector row lacks response field")
        elif not isinstance(row["response"], str):
            status, graded = "nontext", False
        else:
            status, graded = "text", row["response"].strip() == expected[item]
        results[item, 0] = graded
        statuses[status] += 1
    statuses["missing_row"] = len(expected) - len(results)
    return results, dict(statuses)


def summarize(entries):
    """Each wording contributes the same four records within its stratum."""
    summary = {"planned_pairs": len(entries)}
    rates = {}
    for index, name in enumerate(("release", "candidate")):
        available = sum(row[index] is not None for row in entries)
        correct = sum(row[index] is True for row in entries)
        summary[name] = {"available": available, "correct": correct}
        # The full roster has equal denominators per wording; the pooled fraction is their unweighted mean.
        rates[name] = correct / available if available == len(entries) else None
    matched = [(left, right) for left, right in entries if left is not None and right is not None]
    gains = sum(not left and right for left, right in matched)
    losses = sum(left and not right for left, right in matched)
    return {
        **summary,
        "rate": rates,
        "matched_pairs": len(matched),
        "gains": gains,
        "losses": losses,
        "candidate_minus_release": fmean(int(right) - int(left) for left, right in matched)
        if len(matched) == len(entries)
        else None,
    }


def compare(split, release, candidate):
    pairing, records, keys = roster(split)
    expected, members = {}, defaultdict(list)
    for row in pairing:
        wording, record = row["wording"], row["record"]
        source = keys[wording]["source"]
        if row["member"] == "swapped":
            source = OTHER[source]
        expected[row["item_id"]] = str(records[record][source])
        members[wording, record].append(row["item_id"])
    left, left_status = grade_answers(release, expected)
    right, right_status = grade_answers(candidate, expected)
    groups, per_wording, per_author = (
        defaultdict(list),
        defaultdict(lambda: defaultdict(list)),
        defaultdict(lambda: defaultdict(list)),
    )
    for (wording, record), ids in members.items():
        counts = records[record]
        stratum = "equal" if counts[SOURCES[0]] == counts[SOURCES[1]] else "unequal"
        pair = outcome(left, ids, 0), outcome(right, ids, 0)
        groups[stratum].append(pair)
        per_wording[wording][stratum].append(pair)
        per_author[keys[wording]["author"]][stratum].append(pair)

    def grouped(data):
        return {group: summarize(entries) for group, entries in data.items()}

    return {
        "split": split,
        "seed": 0,
        "wordings": len(keys),
        "request_status": {"release": left_status, "candidate": right_status},
        "by_quantity": grouped(groups),
        "by_wording": {w: {"author": keys[w]["author"], **grouped(cells)} for w, cells in per_wording.items()},
        "by_author": {a: grouped(cells) for a, cells in per_author.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "reserved"), required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    report = compare(args.split, read_jsonl(args.release), read_jsonl(args.candidate))
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
