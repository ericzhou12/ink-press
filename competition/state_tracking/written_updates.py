"""Exploratory coverage of post-update numbers in stored, numbered inventory traces.

Run python -m competition.state_tracking.written_updates from the checkout root.
No generation, semantic interpretation of assignments or execution of model text.
"""

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .machine import depends_on, run
from .readout import grade, interval_over_sets, load

RESULTS = Path(__file__).parent / "results"
ARMS = ("release", "e-sft-2", "e-grpo-1")
LABEL = re.compile(r"(?:^[ \t]*(?:step[ \t]*)?|\bstep[ \t]*)(1[012]|[1-9])(?=[ \t.:)]|$)", re.I)
STANDALONE = re.compile(r"(?<!\w)\d+(?!\w)")
DIGITS = re.compile(r"\d+")
MODES = ("first", "standalone", "any")


def segments(text: str, mode: str) -> dict[int, list[Counter]]:
    """Keep step labels out of the count. Never pool two segments to complete a move or swap."""
    if mode not in MODES:
        raise ValueError("Unknown parsing rule")
    found = defaultdict(list)
    numbers = STANDALONE if mode == "standalone" else DIGITS
    for line in text.splitlines():
        labels = list(LABEL.finditer(line))
        for j, match in enumerate(labels):
            step = int(match[1])
            if found[step] and mode != "any":
                continue
            end = labels[j + 1].start() if j + 1 < len(labels) else len(line)
            found[step].append(Counter(map(int, numbers.findall(line[match.end() : end]))))
    return dict(found)


def matches(expected: Counter, parts: list[Counter]) -> bool:
    return any(expected <= values for values in parts)


def updates(item: dict) -> list[tuple[Counter, bool, bool]]:
    """Post-values written by each operation, novelty relative to its operands and relevance to the answer."""
    program = item["program"]
    state, ops = program["start"], program["operations"]
    path = set(depends_on(ops, item["query"]))
    rows = []
    for i, op in enumerate(ops):
        bins = op["bins"]
        operands = {state[name] for name in bins}
        if "amount" in op:
            operands.add(op["amount"])
        if op["kind"] == "double":
            operands.add(2)
        state = run(state, [op])
        outputs = Counter(state[name] for name in (bins[:1] if op["kind"] == "copy" else bins))
        rows.append((outputs, not operands.intersection(outputs), i in path))
    if str(state[item["query"]]) != item["expected"] or len(path) != item["depth"]:
        raise ValueError("Interpreter does not reproduce the item")
    return rows


def inventory(name: str) -> tuple[list, dict]:
    """Use the intersection of archived, seed-zero replies after verifying the frozen files."""
    root = RESULTS / name
    hashes = json.loads((root / "manifest.json").read_text())["sha256"]
    roster = load(root / "release/items.jsonl")
    replies = {}
    for arm in ARMS:
        for filename in ("items.jsonl", "replies.jsonl"):
            rel = f"{arm}/{filename}"
            if hashlib.sha256((root / rel).read_bytes()).hexdigest() != hashes[rel]:
                raise ValueError(f"Changed input: {rel}")
        if load(root / arm / "items.jsonl") != roster:
            raise ValueError("Different questions")
        rows = load(root / arm / "replies.jsonl")
        grades = grade(roster, rows)
        if any(seed != 0 or grades[uid, seed] is None for uid, seed in grades):
            raise ValueError("Unexpected seed or failed request")
        replies[arm] = {r["item_id"]: r for r in rows}
    common = set.intersection(*(set(r) for r in replies.values()))
    return [i for i in roster if i["item_id"] in common], replies


def summarize(rows: list, intervals: bool) -> dict:
    by_set = defaultdict(list)
    for group, hit, foil in rows:
        by_set[group].append(hit - foil)
    result = {
        "steps": len(rows),
        "hits": sum(hit for _, hit, _ in rows),
        "other_depth_rate": mean(foil for _, _, foil in rows),
        "excess": mean(hit - foil for _, hit, foil in rows),
    }
    if intervals:
        result["excess_interval"] = interval_over_sets(by_set)
    return result


def study(name: str, mode: str = "first") -> dict:
    items, replies = inventory(name)
    groups = defaultdict(list)
    truth, shapes = {}, {}
    for item in items:
        group, key = item["set_id"], item["item_id"]
        program = item["program"]
        shape = (program["start"], item["query"], [(op["kind"], op.get("amount")) for op in program["operations"]])
        if shapes.setdefault(group, shape) != shape:
            raise ValueError("Unmatched initial counts, question or operation sequence")
        groups[group].append(key)
        truth[key] = updates(item)
    if any(len(ids) != 6 for ids in groups.values()) or any(len(t) != 12 for t in truth.values()):
        raise ValueError("Expected full sets of six 12-step programs")
    results = {}
    for arm in ARMS:
        subsets = defaultdict(list)
        complete, numbered, tokens = 0, 0, []
        for group, ids in groups.items():
            for key in ids:
                reply = replies[arm][key]
                tokens.append(reply["completion_tokens"])
                lines = segments(reply["reasoning"], mode)
                numbered += len(lines) == 12
                hits = 0
                for i, (expected, novel, relevant) in enumerate(truth[key]):
                    digits = lines.get(i + 1, [])
                    hit = matches(expected, digits)
                    hits += hit
                    others = [truth[k][i][0] for k in ids if k != key]
                    subsets["all"].append((group, hit, mean(matches(o, digits) for o in others)))
                    different = [o for o in others if o != expected]
                    if novel and different:
                        row = (group, hit, mean(matches(o, digits) for o in different))
                        subsets["arithmetic"].append(row)
                        subsets["on_path" if relevant else "off_path"].append(row)
                complete += hits == 12
        results[arm] = {
            "mean_generated_tokens": mean(tokens),
            "all_labels": numbered,
            "all_twelve_hits": complete,
            **{label: summarize(rows, mode == "first") for label, rows in subsets.items()},
        }
    return {"shared_items": len(items), "complete_sets": len(groups), "arms": results}


if __name__ == "__main__":
    report = {name: {mode: study(name, mode) for mode in MODES} for name in ("dev-eval-1", "heldout-1")}
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
