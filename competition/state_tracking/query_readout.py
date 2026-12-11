"""Seal the six completed archives, then score the matched query changes offline."""

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from . import panel_receipt, panel_worker, query_switch

REVISION = "d44af48467520e14849e82675097dada2e05e654"
ARMS = panel_worker.ARMS


def seal(archives, destination):
    """Validate all six archives before writing any responses for the scorer."""
    records = [panel_receipt.seal(p, archives / p.label, REVISION) for p in panel_worker.QUERY_SWITCH]
    if any(r["review_flags"] for r in records):
        raise ValueError("Review flagged output privately")
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    for panel, expected in zip(panel_worker.QUERY_SWITCH, records, strict=True):
        record = panel_receipt.seal(panel, archives / panel.label, REVISION, grader=destination / panel.label)
        if record != expected:
            raise ValueError("Changed archive")
    payload = json.dumps(records, sort_keys=True, indent=2) + "\n"
    (destination / "receipts.json").write_text(payload)
    return hashlib.sha256(payload.encode()).hexdigest()


def load(source, digest):
    """Reject any partial, different or unsealed output before grading."""
    blob = (source / "receipts.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Receipt mismatch")
    records = json.loads(blob, object_pairs_hook=panel_worker.gym.unique_object)
    data = {arm: {} for arm in ARMS}
    for record, part, prompts in zip(records, panel_worker.QUERY_SWITCH, query_switch.panels(), strict=True):
        ids = panel_worker.requests(part, prompts)
        if (
            record["review_flags"]
            or record["revision"] != REVISION
            or record["panel"] != part.label
            or record["inputs_sha256"] != part.digest
            or record["pairs"] != part.count
        ):
            raise ValueError("Unexpected launch")
        for arm in ARMS:
            name = f"{arm}.jsonl"
            blob = (source / part.label / name).read_bytes()
            if hashlib.sha256(blob).hexdigest() != record["grader_sha256"][name]:
                raise ValueError("Changed responses")
            rows = [json.loads(line, object_pairs_hook=panel_worker.gym.unique_object) for line in blob.splitlines()]
            if [row["item_id"] for row in rows] != ids:
                raise ValueError("Unexpected items")
            for row in rows:
                if row["item_id"] in data[arm] or row["error"] is not None or row["seed"] != 0:
                    raise ValueError("Duplicate, failed or mismatched request")
                data[arm][row["item_id"]] = row
    return data


def group(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return list(grouped.values())


def normal(reply):
    if reply["finish_reason"] == "stop" and not reply["malformed"]:
        return (reply["response"] or "").strip() or None
    return None


def saving(a, b):
    return 1 - b / a if a else None


def score(rows, data):
    """Keep each row keyed to the same prompt in both arms."""
    for row in rows:
        r, g = (data[arm][row["item_id"]] for arm in ARMS)
        if r["prompt_tokens"] != g["prompt_tokens"]:
            raise ValueError("Different prompt token counts")
    scored = []
    for item in rows:
        row = {k: item[k] for k in ("block", "order", "position", "depth")}
        for arm in ARMS:
            reply = data[arm][item["item_id"]]
            answer = normal(reply)
            row[arm] = {
                "right": answer == item["expected"],
                "alternate": answer == item["alternate"],
                "answer": answer,
                "tokens": reply["completion_tokens"],
                "cutoff": reply["finish_reason"] == "length",
                "malformed": bool(reply["malformed"]),
            }
        scored.append(row)
    return scored


def totals(rows):
    result = {"n": len(rows)}
    for arm in ARMS:
        result[arm] = {
            k: sum(r[arm][k] for r in rows) for k in ("right", "alternate", "tokens", "cutoff", "malformed")
        }
    result["saving"] = saving(*(result[a]["tokens"] for a in ARMS))
    result["grpo_shorter"] = sum(r["grpo"]["tokens"] < r["release"]["tokens"] for r in rows)
    return result


def paired(groups):
    wins = [tuple(all(r[a]["right"] for r in rows) for a in ARMS) for rows in groups]
    return {
        "n": len(groups),
        "release": sum(x for x, _ in wins),
        "grpo": sum(y for _, y in wins),
        "gains": wins.count((False, True)),
        "losses": wins.count((True, False)),
    }


def block_values(rows):
    pairs = paired(group(rows, ("order",)))
    later = [r for r in rows if r["position"] != 1]
    all_joint = [r for r in rows if all(r[a]["right"] for a in ARMS)]
    joint = [r for r in all_joint if r["position"] != 1]
    return (
        pairs["grpo"] - pairs["release"],
        sum(r["grpo"]["right"] - r["release"]["right"] for r in later),
        *(sum(r[a]["tokens"] for r in subset) for subset in (rows, later, joint, all_joint) for a in ARMS),
    )


def bootstrap(blocks):
    """Stratified program resampling with the nearest-rank convention for endpoints."""
    rng = random.Random(0)
    strata = [[block_values(b) for b in blocks if b[0]["depth"] == d] for d in query_switch.DEPTHS]
    if [len(s) for s in strata] != [6, 6, 6]:
        raise ValueError("Incomplete strata")
    names = [
        "solved_pair_fraction_delta",
        "later_accuracy_delta",
        "overall_saving",
        "later_saving",
        "later_joint_saving",
        "joint_saving",
    ]
    draws = {name: [] for name in names}
    for _ in range(10000):
        sample = [row for stratum in strata for row in rng.choices(stratum, k=6)]
        p, q, a, b, c, d, e, f, g, h = map(sum, zip(*sample, strict=True))
        metrics = (p / 36, q / 36, saving(a, b), saving(c, d), saving(e, f), saving(g, h))
        for name, value in zip(names, metrics, strict=True):
            if value is not None:
                draws[name].append(value)
    return {name: [sorted(v)[249], sorted(v)[9749]] if len(v) == 10000 else None for name, v in draws.items()}


def readout(data):
    roster = query_switch.build()
    if set(data) != set(ARMS) or any(set(data[a]) != {r["item_id"] for r in roster} for a in ARMS):
        raise ValueError("Require the complete paired sample")
    rows = score(roster, data)
    pairs = group(rows, ("block", "order"))
    blocks = group(rows, ("block",))
    first = [r for r in rows if r["position"] == 1]
    later = [r for r in rows if r["position"] != 1]
    joint = [r for r in rows if all(r[a]["right"] for a in ARMS)]
    jlater = [r for r in joint if r["position"] != 1]
    primary = paired(pairs)
    repetitions = {
        a: sum(x[a]["answer"] is not None and x[a]["answer"] == y[a]["answer"] for x, y in pairs) for a in ARMS
    }
    off = totals(later)
    joint_off = totals(jlater)
    verdict = (
        None
        if not jlater
        else (
            primary["grpo"] >= primary["release"]
            and off["grpo"]["right"] >= off["release"]["right"]
            and 5 * joint_off["grpo"]["tokens"] <= 4 * joint_off["release"]["tokens"]
        )
    )
    return {
        "solved_pairs": primary,
        "all_four": paired(blocks),
        "same_normal_answer": repetitions,
        "all": totals(rows),
        "first": totals(first),
        "later": off,
        "joint_success": totals(joint),
        "later_joint_success": joint_off,
        "position": {str(i): totals([r for r in rows if r["position"] == i]) for i in range(1, 5)},
        "depth": {str(i): totals([r for r in rows if r["depth"] == i]) for i in query_switch.DEPTHS},
        "bootstrap_95": bootstrap(blocks),
        "supports_sample_criterion": verdict,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--seal-to", type=Path)
    option.add_argument("--score-sha256")
    args = parser.parse_args()
    if args.seal_to:
        sys.stdout.write(seal(args.folder, args.seal_to) + "\n")
    else:
        output = readout(load(args.folder, args.score_sha256))
        sys.stdout.write(json.dumps(output, sort_keys=True, indent=2, allow_nan=False) + "\n")
