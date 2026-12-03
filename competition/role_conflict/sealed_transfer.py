"""Grade frozen checkpoints on the committed passive reading test from saved replies."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from .fixture_baseline import compare, grade_rows, outcome
from .paired_precision import read_jsonl, summarize
from .sealed_inputs import ANSWERS_SHA256, INPUTS_SHA256, load_committed_inputs

STYLES = ("anchor", "selected-first", "background-first")


def roster(key_rows):
    items = {}
    records = {"same": defaultdict(lambda: defaultdict(dict)), "switch": defaultdict(lambda: defaultdict(dict))}
    relation_by_record = {}
    for row in key_rows:
        prompt, record, member = row["prompt_sha256"], row["pair_id"], row["base_id"]
        relation, style = row["relation"], row["condition"]
        if (
            relation not in records
            or style not in STYLES
            or relation_by_record.setdefault(record, relation) != relation
        ):
            raise ValueError("Invalid record stratum or request style.")
        members = records[relation][record][style]
        if prompt in items or member in members:
            raise ValueError("Duplicate prompt or pair member.")
        members[member] = prompt
        items[prompt] = {"family": "sealed_transfer", "expected": row["expected"]}

    for relation, group in records.items():
        if len(group) < 2:
            raise ValueError("At least two records per stratum are required.")
        for styles in group.values():
            if set(styles) != set(STYLES):
                raise ValueError("Missing request style.")
            gold = {member: items[prompt]["expected"] for member, prompt in styles["anchor"].items()}
            if len(gold) != 2 or len(set(gold.values())) != (1 if relation == "same" else 2):
                raise ValueError("Expected two members whose answers fit the declared stratum.")
            for members in styles.values():
                if {member: items[prompt]["expected"] for member, prompt in members.items()} != gold:
                    raise ValueError("Member identities or expected answers changed across request styles.")
    return items, records


def wording_gap(group, grades, seed):
    differences = {}
    for record, styles in sorted(group.items()):
        selected = outcome(grades, styles["selected-first"].values(), seed)
        background = outcome(grades, styles["background-first"].values(), seed)
        if selected is not None and background is not None:
            differences[record] = ("record", int(selected) - int(background))
    report = {
        "expected": len(group),
        "available": len(differences),
        "selected_minus_background": None,
        "paired_cluster_bootstrap_95pct": None,
    }
    if len(differences) == len(group):
        stats = summarize(differences)
        report["selected_minus_background"] = stats["mean_left_minus_right"]
        report["paired_cluster_bootstrap_95pct"] = stats["bootstrap_95pct_two_sided"]
    return report


def score(key_rows, reference_rows, candidate_rows, seeds=(0,)):
    if not seeds or seeds[0] != 0 or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("List primary seed 0 first, followed by distinct optional sensitivity seeds.")
    items, records = roster(key_rows)
    reference, ref_status = grade_rows(reference_rows, items, seeds)
    candidate, cand_status = grade_rows(candidate_rows, items, seeds)
    by_seed = {}
    for seed in seeds:
        cells, gaps = {}, {}
        for relation, group in records.items():
            cells[relation] = {}
            for style in STYLES:
                units = [(record, styles[style].values()) for record, styles in sorted(group.items())]
                cells[relation][style.replace("-", "_")] = compare(
                    units, reference, candidate, ("reference", "candidate"), (seed,)
                )
            gaps[relation] = {
                name: wording_gap(group, grades, seed)
                for name, grades in (("reference", reference), ("candidate", candidate))
            }
        by_seed[str(seed)] = {"cells": cells, "wording_gap": gaps}
    return {"primary_seed": 0, "conditions": {"reference": ref_status, "candidate": cand_status}, "by_seed": by_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ("inputs", "answers", "reference", "candidate"):
        parser.add_argument(f"--{role}", required=True, type=Path)
    parser.add_argument("--reference-label", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    labels = (args.reference_label.strip(), args.candidate_label.strip())
    if not all(labels) or labels[0] == labels[1]:
        parser.error("Supply two distinct, nonempty checkpoint and serving labels.")
    key = load_committed_inputs(args.inputs, args.answers)
    report = score(key, read_jsonl(args.reference), read_jsonl(args.candidate), args.seeds)
    report["labels"] = dict(zip(("reference", "candidate"), labels, strict=True))
    report["sha256"] = {
        "inputs": INPUTS_SHA256,
        "answers": ANSWERS_SHA256,
        "reference": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
        "candidate": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
