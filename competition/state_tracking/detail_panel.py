"""Requests that ask for more than a bare answer, to see whether an adapter trained to write less still gives what
is asked: shown work on bin questions, three-part questions and IFEval prompts that set a minimum length.

Run: python -m competition.state_tracking.detail_panel build --ifeval input_data.jsonl --out DIR
     python -m competition.state_tracking.detail_panel grade --roster roster.jsonl --replies replies.jsonl --out FILE
     python -m competition.state_tracking.detail_panel readout --roster roster.jsonl --first A.jsonl --second B.jsonl
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean

from competition.role_conflict.general_control_grading import frozen_items, score_item

from . import machine
from .generator import SYSTEM, generate, render
from .public_math import difference, verdict
from .readout import load

STRATA = ("trail", "parts", "ifeval")
TRAIL_SEED = 20261208  # the development seed of the bin questions, one no earlier panel drew from
TRAIL_SETS = 12
TRAIL_DEPTH = 6
TRAIL_STEPS = (3, 6, 9)
PARTS = 12
IFEVAL = 20
IFEVAL_MAX_WORDS = 300  # a prompt is passed over when its minimum length comes to more words than this
WORDS_PER_SENTENCE = 15
WORDS_PER_PARAGRAPH = 60
IFEVAL_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"  # google-research/google-research, Apache-2.0
# SHA-256 of IFEval's files at IFEVAL_COMMIT: its prompts, and the three modules that check a reply.
IFEVAL_SHA256 = {
    "input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
}
LENGTH_INSTRUCTION = "length_constraints:"
LANGDETECT_SEED = 0  # of the language detector behind IFEval's checks of a reply's language
ROSTER_SHA256 = "da310bd3c94899bff0e67317f26d678d05748b3e2380ec63a50130ea68ea4089"  # of the roster ``build`` writes from the pinned files
SEED = 0
STATUSES = ("met", "format", "omission", "cut_off", "malformed", "error")
TRAIL_LINE = re.compile(r"(?:step[ \t]+(\d+)|(final))[ \t]*:[ \t]*(-?\d+)", re.IGNORECASE)
PARTS_LINE = re.compile(r"\(([a-z])\)[ \t]*:?[ \t]+(.*\w.*)", re.IGNORECASE)
LETTERS = ("a", "b", "c")
TRAIL_ASK = (
    "For the {x} bin, give the count after step {a}, after step {b} and after step {c}, and then the count after "
    "the last step. Write four lines and nothing else, in this form:\n"
    "step {a}: <count>\nstep {b}: <count>\nstep {c}: <count>\nfinal: <count>"
)
PARTS_ASK = "Answer all three parts. Write three lines and nothing else, labelled (a), (b) and (c)."


def rank(text: str) -> str:
    """The order of selection: the SHA-256 of a name, so that no reading of a question chooses it."""
    return hashlib.sha256(text.encode()).hexdigest()


def _item(item_id: str, stratum: str, content: str, expected: dict) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    return {"item_id": item_id, "stratum": stratum, "messages": messages, "expected": expected}


def trail_items() -> list[dict]:
    """One bin question from each of TRAIL_SETS new development sets, asked for the queried bin's count after
    each of TRAIL_STEPS and after the last step, in four labelled lines."""
    items = []
    for item in generate("dev", TRAIL_SETS, TRAIL_SEED):
        if item["depth"] != TRAIL_DEPTH:
            continue
        program, query = item["program"], item["query"]
        steps = {str(step): machine.run(program["start"], program["operations"][:step])[query] for step in TRAIL_STEPS}
        steps["final"] = machine.run(program["start"], program["operations"])[query]
        listing = render("dev", program, query).rsplit("\n", 1)[0]
        a, b, c = TRAIL_STEPS
        content = f"{listing}\n{TRAIL_ASK.format(x=query, a=a, b=b, c=c)}"
        items.append(_item(f"detail-trail-{item['set_id']}", "trail", content, steps))
    return items


def parts_items() -> list[dict]:
    """PARTS three-part questions, each of three knowledge and arithmetic questions of the general controls in
    hash order, to be answered on three labelled lines. An item names the control behind each part, whose own
    grader reads that part's answer."""
    pool = [control for control in frozen_items().values() if control["family"] in ("knowledge", "arithmetic")]
    pool.sort(key=lambda control: rank(f"parts/{control['item_id']}"))
    items = []
    for index in range(PARTS):
        three = dict(zip(LETTERS, pool[3 * index : 3 * index + 3], strict=True))
        lines = [f"({letter}) {control['messages'][-1]['content']}" for letter, control in three.items()]
        expected = {letter: control["item_id"] for letter, control in three.items()}
        items.append(_item(f"detail-parts-{index:02d}", "parts", "\n".join([PARTS_ASK, *lines]), expected))
    return items


def words_asked(row: dict) -> int:
    """About how many words the minimum lengths of an IFEval prompt come to, 0 when it sets none."""
    most = 0
    for name, kwargs in zip(row["instruction_id_list"], row["kwargs"], strict=True):
        if name == "length_constraints:number_words" and kwargs.get("relation") == "at least":
            most = max(most, kwargs["num_words"])
        elif name == "length_constraints:number_sentences" and kwargs.get("relation") == "at least":
            most = max(most, kwargs["num_sentences"] * WORDS_PER_SENTENCE)
        elif name == "length_constraints:number_paragraphs":
            most = max(most, kwargs["num_paragraphs"] * WORDS_PER_PARAGRAPH)
    return most


def ifeval_items(rows: list[dict]) -> list[dict]:
    """The first IFEVAL prompts by ``rank`` among those of ``rows`` that set a minimum length of at most
    IFEVAL_MAX_WORDS words. An item keeps the prompt's instructions for IFEval's own checkers."""
    pool = [row for row in rows if 0 < words_asked(row) <= IFEVAL_MAX_WORDS]
    if len(pool) < IFEVAL:
        raise ValueError(f"{len(pool)} IFEval prompts set a minimum length in range, fewer than {IFEVAL}")
    items = []
    for row in sorted(pool, key=lambda row: rank(f"ifeval/{row['key']}"))[:IFEVAL]:
        kwargs = [{name: value for name, value in each.items() if value is not None} for each in row["kwargs"]]
        expected = {"instruction_id_list": row["instruction_id_list"], "kwargs": kwargs, "prompt": row["prompt"]}
        items.append(_item(f"detail-ifeval-{row['key']}", "ifeval", row["prompt"], expected))
    return items


def build_items(ifeval_rows: list[dict]) -> list[dict]:
    """The panel: the trail, parts and IFEval items, all in the order of a hash of their ids so that a run
    stopped early leaves every stratum."""
    items = [*trail_items(), *parts_items(), *ifeval_items(ifeval_rows)]
    return sorted(items, key=lambda item: rank(f"order of {item['item_id']}"))


@functools.cache
def require_ifeval():
    """IFEval's instruction registry at IFEVAL_COMMIT. Raises ImportError naming what to put on the path when it
    is absent, and RuntimeError when a checking module is not the pinned one."""
    try:
        from instruction_following_eval import (  # noqa: PLC0415  an optional dependency
            instructions,
            instructions_registry,
            instructions_util,
        )
    except ImportError as error:
        raise ImportError(
            "detail_panel grades IFEval items with google-research's instruction_following_eval package and its "
            "requirements (absl-py, langdetect, nltk 3.8.1 with punkt, immutabledict) on the path"
        ) from error
    for module in (instructions, instructions_registry, instructions_util):
        path = Path(module.__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != IFEVAL_SHA256[path.name]:
            raise RuntimeError(f"{path.name} is not IFEval's at commit {IFEVAL_COMMIT[:8]}")
    return instructions_registry


def ensure_seeded_language_detection() -> None:
    """Fix langdetect's seed for this process. IFEval's checks of a reply's language call it, and unseeded it
    can read one short text two ways on two runs."""
    from langdetect import DetectorFactory  # noqa: PLC0415  comes with IFEval's requirements, absent elsewhere

    DetectorFactory.seed = LANGDETECT_SEED


def follows(expected: dict, text: str) -> list[bool]:
    """Whether ``text`` follows each instruction of an IFEval item, by IFEval's strict rule, with the language
    detector seeded so that the verdict is the same on every run."""
    registry = require_ifeval()
    ensure_seeded_language_detection()
    followed = []
    for name, kwargs in zip(expected["instruction_id_list"], expected["kwargs"], strict=True):
        instruction = registry.INSTRUCTION_DICT[name](name)
        instruction.build_description(**kwargs)
        arguments = instruction.get_instruction_args()
        if arguments and "prompt" in arguments:
            instruction.build_description(prompt=expected["prompt"])
        followed.append(bool(text.strip()) and bool(instruction.check_following(text)))
    return followed


def labelled_lines(stratum: str, text: str) -> list[tuple[str, str] | None]:
    """Each line of ``text`` as its (label, value), or None for a line that is not one labelled line of the
    stratum's form: ``step 3: 14`` or ``final: 14`` on a trail, ``(a) Paris`` on a three-part question."""
    found = []
    for line in text.strip().split("\n"):
        if stratum == "trail":
            match = TRAIL_LINE.fullmatch(line.strip())
            found.append(match and ((match[1] or "final").lower(), match[3]))
        else:
            match = PARTS_LINE.fullmatch(line.strip())
            found.append(match and (match[1].lower(), match[2].strip()))
    return found


def _value_is_right(stratum: str, expected, value: str) -> bool:
    if stratum == "trail":
        return int(value) == expected
    answer = {"error": None, "malformed": False, "finish_reason": "stop", "response": value, "tool_calls": None}
    return score_item(frozen_items()[expected], answer)["strict"]


def grade_one(item: dict, reply: dict) -> dict:
    """What one reply did with its request. ``status`` is one of STATUSES: "met" when the reply ended normally
    and is exactly what was asked (the requested labelled lines in order and nothing else, or every instruction
    of an IFEval prompt); "format" when everything asked is there and the form is not kept; "omission" when
    something asked is absent (on IFEval, a length instruction not followed). These are readings of structure: a
    line without its colon counts as absent, and no status says whether the content of a reply leaves something
    out. ``covered`` says that every requested line or length is there in its form, ``coverage`` how many of the
    requested things are, and ``right`` the share of the requested values that are right, None on IFEval.
    ``met`` is None for a failed request."""
    text, expected, stratum = reply.get("response"), item["expected"], item["stratum"]
    grade = {
        "item_id": item["item_id"],
        "stratum": stratum,
        "seed": reply.get("seed"),
        "tokens": reply.get("completion_tokens"),
        "prompt_tokens": reply.get("prompt_tokens"),
        "visible_chars": len(text) if isinstance(text, str) else None,
        "covered": False,
        "coverage": 0,
        "right": None,
    }
    if reply.get("error"):
        return {**grade, "status": "error", "met": None, "covered": None}
    if reply.get("finish_reason") == "length":
        return {**grade, "status": "cut_off", "met": False}
    if reply.get("malformed") or reply.get("finish_reason") != "stop" or not isinstance(text, str):
        return {**grade, "status": "malformed", "met": False}
    if stratum == "ifeval":
        followed = follows(expected, text)
        names = expected["instruction_id_list"]
        length = all(f for name, f in zip(names, followed, strict=True) if name.startswith(LENGTH_INSTRUCTION))
        other = all(f for name, f in zip(names, followed, strict=True) if not name.startswith(LENGTH_INSTRUCTION))
        status = "met" if length and other else "format" if length else "omission"
        return {
            **grade,
            "status": status,
            "met": status == "met",
            "covered": length,
            "coverage": sum(followed),
            "length_followed": length,
            "other_followed": other,
        }
    lines = labelled_lines(stratum, text)
    values = dict(filter(None, lines))
    coverage = sum(label in values for label in expected)
    exact = None not in lines and [label for label, _ in lines] == list(expected)
    right = mean(label in values and _value_is_right(stratum, key, values[label]) for label, key in expected.items())
    status = "met" if exact else "format" if coverage == len(expected) else "omission"
    return {
        **grade,
        "status": status,
        "met": exact,
        "covered": coverage == len(expected),
        "coverage": coverage,
        "right": right,
    }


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
    """What keeps two graded collections from a verdict: a request without a reply, a failed request, a seed
    other than SEED, or a request whose prompt the two models were given at different lengths."""
    found = []
    if len(items) != TRAIL_SETS + PARTS + IFEVAL:
        found.append(f"the roster holds {len(items)} of {TRAIL_SETS + PARTS + IFEVAL} requests")
    for label, grades in (("first", first), ("second", second)):
        if len(grades) != len(items):
            found.append(f"the {label} collection holds {len(grades)} of {len(items)} requests")
        if any(grade["status"] == "error" for grade in grades.values()):
            found.append(f"the {label} collection has failed requests")
        if any(grade["seed"] != SEED for grade in grades.values()):
            found.append(f"the {label} collection is not all at seed {SEED}")
    both = [item["item_id"] for item in items if item["item_id"] in first and item["item_id"] in second]
    if any(first[i]["prompt_tokens"] is None or first[i]["prompt_tokens"] != second[i]["prompt_tokens"] for i in both):
        found.append("a prompt has different lengths in the two collections")
    return found


def readout(items: list[dict], first: list[dict], second: list[dict]) -> dict:
    """Per stratum and for all requests, on those both collections graded: each side's counts by status, of
    requests met and of requests covered, with mean visible characters of the replies that ended normally and
    mean generated tokens; the second's share met and share covered less the first's, with intervals over
    requests; and the requests only one side met. ``verdict`` is ``public_math.verdict`` of the pooled
    difference in the share met, and None while ``problems`` finds any."""
    a, b = grade(items, first), grade(items, second)
    report = {"problems": problems(items, a, b)}
    for name in (*STRATA, "all"):
        ids = [item["item_id"] for item in items if name in (item["stratum"], "all")]
        pairs = {
            i: (a[i], b[i]) for i in ids if i in a and i in b and a[i]["met"] is not None and b[i]["met"] is not None
        }
        sides = {}
        for label, index in (("first", 0), ("second", 1)):
            graded = [pair[index] for pair in pairs.values()]
            finished = [g["visible_chars"] for g in graded if g["status"] in ("met", "format", "omission")]
            sides[label] = {
                "by_status": {status: sum(g["status"] == status for g in graded) for status in STATUSES},
                "met": sum(g["met"] for g in graded),
                "covered": sum(g["covered"] for g in graded),
                "mean_visible_chars": mean(finished) if finished else None,
                "mean_generated_tokens": mean(g["tokens"] for g in graded) if graded else None,
            }
            if name == "ifeval":
                sides[label]["length_followed"] = sum(g.get("length_followed", False) for g in graded)
                sides[label]["other_followed"] = sum(g.get("other_followed", False) for g in graded)
        report[name] = {
            "requests": len(ids),
            "pairs": len(pairs),
            **sides,
            "met_difference": difference(pairs, "met"),
            "covered_difference": difference(pairs, "covered"),
            "only_first_met": sum(x["met"] and not y["met"] for x, y in pairs.values()),
            "only_second_met": sum(y["met"] and not x["met"] for x, y in pairs.values()),
        }
    pooled = report["all"]["met_difference"]["difference"]
    report["verdict"] = None if report["problems"] or pooled is None else verdict(pooled)
    return report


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
    build = commands.add_parser("build", help="write roster.jsonl and the answer-free inputs.jsonl into a directory")
    build.add_argument("--ifeval", required=True, help="input_data.jsonl of google-research's IFEval")
    build.add_argument("--out", required=True)
    check = commands.add_parser("grade", help="grade one collection of replies")
    check.add_argument("--roster", required=True)
    check.add_argument("--replies", required=True)
    check.add_argument("--out", required=True)
    read = commands.add_parser("readout", help="compare two collections on one roster")
    read.add_argument("--roster", required=True)
    read.add_argument("--first", required=True, help="replies of the untrained release")
    read.add_argument("--second", required=True, help="replies of the adapter")
    a = ap.parse_args()
    if a.command == "build":
        if hashlib.sha256(Path(a.ifeval).read_bytes()).hexdigest() != IFEVAL_SHA256["input_data.jsonl"]:
            raise ValueError(f"{a.ifeval} is not IFEval's input_data.jsonl at commit {IFEVAL_COMMIT[:8]}")
        items = build_items(load(a.ifeval))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        _write(out / "roster.jsonl", items)
        _write(out / "inputs.jsonl", [{"item_id": item["item_id"], "messages": item["messages"]} for item in items])
    elif a.command == "grade":
        _write(Path(a.out), list(grade(load_roster(a.roster), load(a.replies)).values()))
    else:
        report = readout(load_roster(a.roster), load(a.first), load(a.second))
        sys.stdout.write(json.dumps(report, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
