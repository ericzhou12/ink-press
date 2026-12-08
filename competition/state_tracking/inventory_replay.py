"""Build a standalone replay of two selected development examples from local archives.

python -BS -m competition.state_tracking.inventory_replay --out /path/to/new.html
"""

import argparse
import hashlib
import json
from pathlib import Path

from . import machine, mit_length

HERE = Path(__file__).resolve().parent
DEV_ID = "dev-bins-0000::depth-1"
LONG_ID = "ml1-dev-bins-24x4-0002::depth-8"


def read_rows(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Archive changed: {path.name}")
    return [json.loads(line) for line in data.splitlines()]


def example(item, arms):
    """Expose the question, deterministic states and final answers only."""
    query = item["query"]
    start, ops = item["program"]["start"], item["program"]["operations"]
    states = [machine.run(start, ops[:i]) for i in range(len(ops) + 1)]
    prompt = item["messages"][1]["content"]
    steps = prompt.splitlines()[1 : len(ops) + 1]
    relevant = [i + 1 for i in machine.depends_on(ops, query)]
    if item["split"] != "dev" or item["item_id"] not in (DEV_ID, LONG_ID):
        raise ValueError("Expected a selected development example")
    if str(states[-1][query]) != item["expected"] or len(relevant) != item["depth"]:
        raise ValueError("Reference mismatch")
    if len(steps) != len(ops) or any(not line.startswith(f"{i}. ") for i, line in enumerate(steps, 1)):
        raise ValueError("Unexpected step labels")
    answers = []
    for rows in arms:
        (row,) = [r for r in rows if r["item_id"] == item["item_id"] and r["seed"] == 0]
        if row["finish_reason"] != "stop" or row["error"] or row.get("malformed") or row.get("tool_calls"):
            raise ValueError("Expected an ordinary stop")
        answers.append({"answer": row["response"].strip(), "tokens": row["completion_tokens"]})
    return {
        "id": item["item_id"],
        "prompt": prompt,
        "query": query,
        "states": states,
        "relevant": relevant,
        "answers": answers,
    }


def examples():
    short = HERE / "results/paired-dev-1"
    long = HERE / "results/mit-length-1/raw"
    digests = json.loads((short / "sha256.json").read_bytes())
    sums = {name: sha for sha, name in (line.split() for line in (long / "finished.sha256").read_text().splitlines())}
    (first,) = [
        r for r in read_rows(short / "release/items.jsonl", digests["release/items.jsonl"]) if r["item_id"] == DEV_ID
    ]
    (second,) = [r for r in mit_length.items() if r["item_id"] == LONG_ID]
    arms = ("release", "adapter")
    return [
        example(first, [read_rows(short / a / "replies.jsonl", digests[f"{a}/replies.jsonl"]) for a in arms]),
        example(second, [read_rows(long / f"{a}.jsonl", sums[f"{a}.jsonl"]) for a in arms]),
    ]


def render():
    template = (HERE / "inventory_replay.html.in").read_text(encoding="utf-8")
    payload = json.dumps(examples(), sort_keys=True).replace("<", r"\u003c")
    if template.count("@@EXAMPLES@@") != 1:
        raise ValueError("Missing or repeated data slot")
    return template.replace("@@EXAMPLES@@", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="a new HTML file outside the checkout")
    out = parser.parse_args().out
    if out.resolve().is_relative_to(HERE.parents[1]):
        parser.error("Choose a destination outside the checkout")
    page = render()
    with out.open("x", encoding="utf-8") as f:
        f.write(page)
