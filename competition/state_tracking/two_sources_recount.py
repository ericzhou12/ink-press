"""Recount TWO-SOURCES-1 from its blind requests and raw replies. The answer key and the layout of the panel are
worked out here from the displayed English alone: which requests share a program, which question of a program
depends on one starting count and which on two, and the contrast its design registered.

Run: python -m competition.state_tracking.two_sources_recount REQUESTS RELEASE ADAPTER --out recount.json
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean

from .readout import load

REQUESTS_SHA256 = "05ac800ffddf7b78f0f0fb88a0b255424a4dba32317b910aa6c9f166c9793be2"
KEY_SHA256 = "34602ceb864b19f56954f5adbdac86c7cfa1d9f1b3f9f65585dca0bad15d0693"  # of "item_id answer" lines
PROGRAMS = 10
VARIANTS = 4
CONDITIONS = {(0, 0, 0, 0, 2): "one_source", (0, 0, 0, 1, 1): "two_sources"}
START = re.compile(r"the (\w+) bin contains (\d+) units")
STEPS = (
    (re.compile(r"(\d+) units leave the (\w+) bin and go to the (\w+) bin\."), "move"),
    (re.compile(r"The (\w+) bin and the (\w+) bin trade their whole contents\."), "swap"),
    (re.compile(r"The (\w+) bin gives up (\d+) units\."), "remove"),
    (re.compile(r"The (\w+) bin receives (\d+) units\."), "add"),
    (re.compile(r"The (\w+) bin is refilled or drained until it matches the (\w+) bin\."), "copy"),
    (re.compile(r"The count in the (\w+) bin is multiplied by two\."), "double"),
)
ASK = re.compile(
    r"Once all steps are complete, how many units are in the (\w+) and (\w+) bins combined\? Give just the number\."
)
NUMBERED = re.compile(r"(\d+)\. (.*)")


def parse(prompt: str) -> tuple[dict[str, int], list[str], tuple[str, str]]:
    """The starting counts, the steps without their numbers and the two bins asked about. Raises ValueError on a
    prompt that is not a starting line, numbered steps, a blank line and the sum question."""
    lines = prompt.splitlines()
    ask = ASK.fullmatch(lines[-1]) if len(lines) > 3 else None
    if not ask or not lines[0].startswith("Initially, ") or lines[-2] != "":
        raise ValueError("the prompt is not a starting line, numbered steps and the sum question")
    steps = []
    for number, line in enumerate(lines[1:-2], 1):
        numbered = NUMBERED.fullmatch(line)
        if not numbered or int(numbered[1]) != number:
            raise ValueError(f"unexpected step line {line!r}")
        steps.append(numbered[2])
    return {name: int(count) for name, count in START.findall(lines[0])}, steps, (ask[1], ask[2])


def run(start: dict[str, int], steps: list[str]) -> dict[str, int]:
    """The counts after ``steps``. Raises ValueError on a sentence that is none of the six forms."""
    bins = dict(start)
    for step in steps:
        for pattern, kind in STEPS:
            m = pattern.fullmatch(step)
            if not m:
                continue
            if kind == "move":
                bins[m[2]] -= int(m[1])
                bins[m[3]] += int(m[1])
            elif kind == "swap":
                bins[m[1]], bins[m[2]] = bins[m[2]], bins[m[1]]
            elif kind == "remove":
                bins[m[1]] -= int(m[2])
            elif kind == "add":
                bins[m[1]] += int(m[2])
            elif kind == "copy":
                bins[m[1]] = bins[m[2]]
            else:
                bins[m[1]] *= 2
            break
        else:
            raise ValueError(f"unparsed step {step!r}")
    return bins


def answer(prompt: str) -> int:
    start, steps, (first, second) = parse(prompt)
    final = run(start, steps)
    return final[first] + final[second]


def condition(prompt: str) -> str:
    """How many starting counts the answer depends on: "one_source" when one more unit in one starting count
    moves the answer by two and no other count moves it, "two_sources" when two starting counts each move it by
    one. Raises ValueError on any other question."""
    start, steps, (first, second) = parse(prompt)
    base = answer(prompt)
    moved = []
    for name in start:
        final = run({**start, name: start[name] + 1}, steps)
        moved.append(final[first] + final[second] - base)
    if tuple(sorted(moved)) not in CONDITIONS:
        raise ValueError(f"the answer moves by {sorted(moved)} with the starting counts")
    return CONDITIONS[tuple(sorted(moved))]


def layout(requests: list[dict]) -> dict[str, dict]:
    """By item id: its answer, its program (a digest of its steps), its condition and its query (program and
    condition). Raises ValueError unless there are PROGRAMS programs, each with one question of each condition
    in VARIANTS versions, and the key is the registered one."""
    rows = {}
    for request in requests:
        prompt = request["messages"][-1]["content"]
        program = hashlib.sha256("\n".join(parse(prompt)[1]).encode()).hexdigest()[:12]
        kind = condition(prompt)
        rows[request["item_id"]] = {
            "answer": str(answer(prompt)),
            "program": program,
            "condition": kind,
            "query": f"{program}/{kind}",
        }
    queries = {}
    for row in rows.values():
        queries[row["query"]] = queries.get(row["query"], 0) + 1
    programs = {row["program"] for row in rows.values()}
    if len(rows) != len(requests) or len(programs) != PROGRAMS or len(queries) != 2 * PROGRAMS:
        raise ValueError("the requests are not ten programs with two questions each")
    if set(queries.values()) != {VARIANTS}:
        raise ValueError("a question does not come in four versions")
    key = "".join(f"{request['item_id']} {rows[request['item_id']]['answer']}\n" for request in requests)
    if hashlib.sha256(key.encode()).hexdigest() != KEY_SHA256:
        raise ValueError("the key worked out here is not the registered one")
    return rows


def score(expected: str, reply: dict) -> dict:
    """A reply is right when it stopped normally and its text, trimmed, is the exact number."""
    text = reply.get("response")
    stopped = not reply.get("error") and not reply.get("malformed") and reply.get("finish_reason") == "stop"
    return {
        "right": bool(stopped and isinstance(text, str) and text.strip() == expected),
        "cut_off": reply.get("finish_reason") == "length",
        "tokens": reply["completion_tokens"],
    }


def arm(rows: dict[str, dict], requests: list[dict], replies: list[dict]) -> dict[str, dict]:
    """Every request's score. Raises ValueError unless the replies are one for each request, in order, at seed 0
    with no failed request."""
    wanted = [(request["item_id"], 0) for request in requests]
    if [(reply["item_id"], reply["seed"]) for reply in replies] != wanted or any(r.get("error") for r in replies):
        raise ValueError("an arm does not hold one answered reply at seed 0 for each request, in order")
    return {reply["item_id"]: score(rows[reply["item_id"]]["answer"], reply) for reply in replies}


def _solved(rows: dict[str, dict], scores: dict[str, dict], kind: str, skip: str | None = None) -> set[str]:
    """The queries of ``kind`` whose four versions are all right, leaving out the program ``skip``."""
    right = {}
    for item_id, row in rows.items():
        if row["condition"] == kind and row["program"] != skip:
            right.setdefault(row["query"], []).append(scores[item_id]["right"])
    return {query for query, each in right.items() if all(each)}


def contrast(rows: dict[str, dict], release: dict, adapter: dict, skip: str | None = None) -> int:
    """The adapter's change in queries solved with two sources less its change with one source."""
    change = {
        kind: len(_solved(rows, adapter, kind, skip)) - len(_solved(rows, release, kind, skip))
        for kind in CONDITIONS.values()
    }
    return change["two_sources"] - change["one_source"]


def recount(requests: list[dict], release_replies: list[dict], adapter_replies: list[dict]) -> dict:
    """The registered readout: for each condition the queries solved, replies right, cutoffs and mean generated
    tokens of each model, the queries only one model solved, and the saving on replies both have right; then
    the contrast, and the contrast with each program left out. Raises as ``layout`` and ``arm`` do, and when the
    two models were given a prompt at different lengths."""
    rows = layout(requests)
    if [r["prompt_tokens"] for r in release_replies] != [r["prompt_tokens"] for r in adapter_replies]:
        raise ValueError("a prompt has different lengths in the two arms")
    release, adapter = arm(rows, requests, release_replies), arm(rows, requests, adapter_replies)
    report = {"run": "TWO-SOURCES-1", "requests": len(requests), "programs": PROGRAMS}
    for kind in CONDITIONS.values():
        ids = [item_id for item_id, row in rows.items() if row["condition"] == kind]
        both = [i for i in ids if release[i]["right"] and adapter[i]["right"]]
        sides = {}
        for name, scores in (("release", release), ("adapter", adapter)):
            sides[name] = {
                "queries_solved": len(_solved(rows, scores, kind)),
                "replies_right": sum(scores[i]["right"] for i in ids),
                "cut_off": sum(scores[i]["cut_off"] for i in ids),
                "mean_generated_tokens": mean(scores[i]["tokens"] for i in ids),
            }
        solved_release, solved_adapter = _solved(rows, release, kind), _solved(rows, adapter, kind)
        report[kind] = {
            "queries": PROGRAMS,
            "replies": len(ids),
            **sides,
            "queries_only_release_solved": sorted(solved_release - solved_adapter),
            "queries_only_adapter_solved": sorted(solved_adapter - solved_release),
            "replies_both_right": len(both),
            "token_saving_both_right": (
                1 - sum(adapter[i]["tokens"] for i in both) / sum(release[i]["tokens"] for i in both) if both else None
            ),
        }
    report["contrast"] = contrast(rows, release, adapter)
    report["contrast_without_each_program"] = {
        program: contrast(rows, release, adapter, skip=program)
        for program in sorted({r["program"] for r in rows.values()})
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("requests", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.requests.read_bytes()).hexdigest() != REQUESTS_SHA256:
        raise ValueError(f"{args.requests} is not the registered request file")
    report = recount(load(str(args.requests)), load(str(args.release)), load(str(args.adapter)))
    report["replies_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (("release", args.release), ("adapter", args.adapter))
    }
    blob = json.dumps(report, indent=1, sort_keys=True) + "\n"
    args.out.write_text(blob)
    sys.stdout.write(blob)


if __name__ == "__main__":
    main()
