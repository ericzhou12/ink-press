"""A sample of IFEval prompts, to see whether an adapter trained to write less still follows written instructions:
which prompts are asked, and how two models' replies to them are graded and compared.

Run: python -m competition.state_tracking.ifeval_panel build --ifeval input_data.jsonl --out DIR
     python -m competition.state_tracking.ifeval_panel readout --roster roster.jsonl --first A.jsonl --second B.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

from .detail_panel import IFEVAL_COMMIT, IFEVAL_SHA256, follows, ifeval_items, rank
from .generator import SYSTEM
from .public_math import difference, verdict
from .readout import load

PROMPTS = 80
PILOT = 20  # the prompts next in the order of selection, sent to the hosted release for their lengths only
SEED = 0
STATUSES = ("met", "missed", "cut_off", "malformed", "error")
ROSTER_SHA256 = "ddb98a36faad4b4682b8f54e5b94db636e28e62a4f86f6e96b73f5c751ad3cbe"  # of the roster ``build`` writes from the pinned prompts


def _ordered(rows: list[dict]) -> list[dict]:
    """The IFEval prompts that DETAIL-1 did not ask, in the order of a hash of their keys."""
    asked = {item["item_id"].removeprefix("detail-ifeval-") for item in ifeval_items(rows)}
    pool = [row for row in rows if str(row["key"]) not in asked]
    return sorted(pool, key=lambda row: rank(f"ifeval-panel/{row['key']}"))


def _items(rows: list[dict], prefix: str) -> list[dict]:
    items = []
    for row in rows:
        kwargs = [{name: value for name, value in each.items() if value is not None} for each in row["kwargs"]]
        expected = {"instruction_id_list": row["instruction_id_list"], "kwargs": kwargs, "prompt": row["prompt"]}
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["prompt"]}]
        items.append({"item_id": f"{prefix}-{row['key']}", "messages": messages, "expected": expected})
    return items


def build_items(rows: list[dict]) -> list[dict]:
    """The panel: the first PROMPTS prompts of ``rows`` by hash among those DETAIL-1 did not ask. An item keeps
    the prompt's instructions for IFEval's own checkers. Raises when too few prompts are left."""
    ordered = _ordered(rows)
    if len(ordered) < PROMPTS + PILOT:
        raise ValueError(f"{len(ordered)} IFEval prompts are left, fewer than {PROMPTS + PILOT}")
    return _items(ordered[:PROMPTS], "ifeval")


def pilot_items(rows: list[dict]) -> list[dict]:
    """The PILOT prompts after the panel's in the same order. None of them is in the panel."""
    return _items(_ordered(rows)[PROMPTS : PROMPTS + PILOT], "ifeval-pilot")


def family(instruction: str) -> str:
    """The kind of an IFEval instruction: the part of its name before the colon."""
    return instruction.partition(":")[0]


def grade_one(item: dict, reply: dict) -> dict:
    """What one reply did with its prompt. ``status`` is one of STATUSES: "met" when the reply ended normally
    and follows every instruction by IFEval's strict rule, "missed" when it ended normally and does not.
    ``followed`` holds the verdict on each instruction, in the prompt's order, for a reply that ended normally.
    ``met`` is None for a failed request."""
    text = reply.get("response")
    grade = {
        "item_id": item["item_id"],
        "seed": reply.get("seed"),
        "tokens": reply.get("completion_tokens"),
        "prompt_tokens": reply.get("prompt_tokens"),
        "visible_words": len(text.split()) if isinstance(text, str) else None,
        "followed": None,
    }
    if reply.get("error"):
        return {**grade, "status": "error", "met": None}
    if reply.get("finish_reason") == "length":
        return {**grade, "status": "cut_off", "met": False}
    if reply.get("malformed") or reply.get("finish_reason") != "stop" or not isinstance(text, str):
        return {**grade, "status": "malformed", "met": False}
    followed = follows(item["expected"], text)
    return {**grade, "status": "met" if all(followed) else "missed", "met": all(followed), "followed": followed}


def grade(items: list[dict], replies: list[dict]) -> dict[str, dict]:
    """``grade_one`` of every reply by item id. Raises on a reply to an unknown item and on two replies to one
    item."""
    known = {item["item_id"]: item for item in items}
    grades = {}
    for reply in replies:
        if reply["item_id"] not in known:
            raise ValueError(f"a reply names {reply['item_id']!r}, which the roster does not hold")
        if reply["item_id"] in grades:
            raise ValueError(f"two replies for {reply['item_id']!r}")
        grades[reply["item_id"]] = grade_one(known[reply["item_id"]], reply)
    return grades


def problems(items: list[dict], first: dict[str, dict], second: dict[str, dict]) -> list[str]:
    """What keeps two graded collections from a verdict: a roster of another size, a prompt without a reply, a
    failed request, a seed other than SEED, or a prompt the two models were given at different lengths."""
    found = []
    if len(items) != PROMPTS:
        found.append(f"the roster holds {len(items)} of {PROMPTS} prompts")
    for label, grades in (("first", first), ("second", second)):
        if len(grades) != len(items):
            found.append(f"the {label} collection holds {len(grades)} of {len(items)} prompts")
        if any(grade["status"] == "error" for grade in grades.values()):
            found.append(f"the {label} collection has failed requests")
        if any(grade["seed"] != SEED for grade in grades.values()):
            found.append(f"the {label} collection is not all at seed {SEED}")
    both = [item["item_id"] for item in items if item["item_id"] in first and item["item_id"] in second]
    if any(first[i]["prompt_tokens"] is None or first[i]["prompt_tokens"] != second[i]["prompt_tokens"] for i in both):
        found.append("a prompt has different lengths in the two collections")
    return found


def _side(items: dict[str, dict], graded: list[dict]) -> dict:
    """One model's counts over its graded replies: by status, prompts met, single instructions followed of those
    asked (a reply that did not end normally follows none), the same by family, and mean lengths."""
    asked, kept = {}, {}
    for grade in graded:
        names = items[grade["item_id"]]["expected"]["instruction_id_list"]
        for name, ok in zip(names, grade["followed"] or [False] * len(names), strict=True):
            asked[family(name)] = asked.get(family(name), 0) + 1
            kept[family(name)] = kept.get(family(name), 0) + ok
    finished = [grade["visible_words"] for grade in graded if grade["status"] in ("met", "missed")]
    return {
        "by_status": {status: sum(grade["status"] == status for grade in graded) for status in STATUSES},
        "met": sum(grade["met"] for grade in graded),
        "instructions_followed": sum(kept.values()),
        "instructions_asked": sum(asked.values()),
        "by_family": {name: {"followed": kept[name], "asked": asked[name]} for name in sorted(asked)},
        "mean_visible_words": mean(finished) if finished else None,
        "mean_generated_tokens": mean(grade["tokens"] for grade in graded) if graded else None,
    }


def readout(items: list[dict], first: list[dict], second: list[dict]) -> dict:
    """On the prompts both collections graded: each side's counts, the second's share of prompts met less the
    first's with its interval over prompts, and the prompts only one side met. ``verdict`` is
    ``public_math.verdict`` of that difference, and None while ``problems`` finds any."""
    a, b = grade(items, first), grade(items, second)
    known = {item["item_id"]: item for item in items}
    pairs = {
        i: (a[i], b[i]) for i in known if i in a and i in b and a[i]["met"] is not None and b[i]["met"] is not None
    }
    gap = difference(pairs, "met")
    found = problems(items, a, b)
    return {
        "problems": found,
        "prompts": len(items),
        "pairs": len(pairs),
        "first": _side(known, [pair[0] for pair in pairs.values()]),
        "second": _side(known, [pair[1] for pair in pairs.values()]),
        "met_difference": gap,
        "only_first_met": sorted(i for i, (x, y) in pairs.items() if x["met"] and not y["met"]),
        "only_second_met": sorted(i for i, (x, y) in pairs.items() if y["met"] and not x["met"]),
        "verdict": None if found or gap["difference"] is None else verdict(gap["difference"]),
    }


def load_roster(path: str) -> list[dict]:
    """The roster at ``path``. Raises ValueError when the file is not the one ``build`` writes, so that no verdict
    is read off a shortened or edited roster."""
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != ROSTER_SHA256:
        raise ValueError(f"{path} is not the panel's roster, whose SHA-256 is {ROSTER_SHA256}")
    return load(path)


def _write(path: Path, records: list[dict]) -> None:
    blob = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    path.write_text(blob)
    sys.stdout.write(f"{len(records)} rows -> {path}, sha256 {hashlib.sha256(blob.encode()).hexdigest()}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write roster.jsonl, the answer-free inputs.jsonl and pilot.jsonl")
    build.add_argument("--ifeval", required=True, help="input_data.jsonl of google-research's IFEval")
    build.add_argument("--out", required=True)
    read = commands.add_parser("readout", help="compare two collections on the roster")
    read.add_argument("--roster", required=True)
    read.add_argument("--first", required=True, help="replies of the untrained release")
    read.add_argument("--second", required=True, help="replies of the adapter")
    a = ap.parse_args()
    if a.command == "build":
        if hashlib.sha256(Path(a.ifeval).read_bytes()).hexdigest() != IFEVAL_SHA256["input_data.jsonl"]:
            raise ValueError(f"{a.ifeval} is not IFEval's input_data.jsonl at commit {IFEVAL_COMMIT[:8]}")
        rows, out = load(a.ifeval), Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        items = build_items(rows)
        _write(out / "roster.jsonl", items)
        for name, chosen in (("inputs.jsonl", items), ("pilot.jsonl", pilot_items(rows))):
            _write(out / name, [{"item_id": item["item_id"], "messages": item["messages"]} for item in chosen])
    else:
        report = readout(load_roster(a.roster), load(a.first), load(a.second))
        sys.stdout.write(json.dumps(report, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
