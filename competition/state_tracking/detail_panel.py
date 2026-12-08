"""Requests that ask for more than a bare answer, to see whether an adapter trained to write less still gives what
is asked: shown work on bin questions, three-part questions and IFEval prompts that set a minimum length.

Run: python -m competition.state_tracking.detail_panel build --ifeval input_data.jsonl --out DIR
     python -m competition.state_tracking.detail_panel grade --roster roster.jsonl --replies replies.jsonl --out FILE
     python -m competition.state_tracking.detail_panel readout --roster roster.jsonl --first A.jsonl --second B.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from statistics import mean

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
CONTROLS = Path(__file__).resolve().parents[1] / "role_conflict" / "results" / "general-controls-1"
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


def parts_items(controls: Path = CONTROLS) -> list[dict]:
    """PARTS three-part questions, each of three knowledge and arithmetic questions of the general controls in
    hash order, to be answered on three labelled lines."""
    answers = {row["item_id"]: row["answer"] for row in load(controls / "independent-keys.jsonl")}
    pool = [row for row in load(controls / "inputs.jsonl") if row["family"] in ("knowledge", "arithmetic")]
    pool.sort(key=lambda row: rank(f"parts/{row['item_id']}"))
    items = []
    for index in range(PARTS):
        three = pool[3 * index : 3 * index + 3]
        lines = [f"({letter}) {row['messages'][-1]['content']}" for letter, row in zip(LETTERS, three, strict=True)]
        expected = {letter: answers[row["item_id"]] for letter, row in zip(LETTERS, three, strict=True)}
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


def build_items(ifeval_rows: list[dict], controls: Path = CONTROLS) -> list[dict]:
    """The panel: the trail, parts and IFEval items, all in the order of a hash of their ids so that a run
    stopped early leaves every stratum."""
    items = [*trail_items(), *parts_items(controls), *ifeval_items(ifeval_rows)]
    return sorted(items, key=lambda item: rank(f"order of {item['item_id']}"))


def require_ifeval():
    """IFEval's instruction registry. Raises ImportError naming what to put on the path when it is absent."""
    try:
        from instruction_following_eval import instructions_registry  # noqa: PLC0415  an optional dependency
    except ImportError as error:
        raise ImportError(
            "detail_panel grades IFEval items with google-research's instruction_following_eval package and its "
            "requirements (absl-py, langdetect, nltk with punkt, immutabledict) on the path"
        ) from error
    return instructions_registry


def follows(expected: dict, text: str) -> list[bool]:
    """Whether ``text`` follows each instruction of an IFEval item, by IFEval's strict rule."""
    registry = require_ifeval()
    followed = []
    for name, kwargs in zip(expected["instruction_id_list"], expected["kwargs"], strict=True):
        instruction = registry.INSTRUCTION_DICT[name](name)
        instruction.build_description(**kwargs)
        arguments = instruction.get_instruction_args()
        if arguments and "prompt" in arguments:
            instruction.build_description(prompt=expected["prompt"])
        followed.append(bool(text.strip()) and bool(instruction.check_following(text)))
    return followed


def _labelled(text: str, label: str, value: str) -> list[str]:
    return re.findall(rf"^[ \t]*{label}[ \t]*:?[ \t]*({value})[ \t]*$", text, flags=re.IGNORECASE | re.MULTILINE)


def grade_one(item: dict, reply: dict) -> dict:
    """What one reply did with its request. ``met`` is True when the reply ended normally and gave everything
    asked: every labelled line of a trail or a three-part question, or every instruction of an IFEval prompt.
    ``right`` is the share of the requested values that are right, None for an IFEval item. ``met`` is None for
    a failed request, and a reply cut off at the token limit has met nothing."""
    text, expected = reply.get("response"), item["expected"]
    grade = {
        "item_id": item["item_id"],
        "stratum": item["stratum"],
        "cut_off": reply.get("finish_reason") == "length",
        "tokens": reply.get("completion_tokens"),
        "visible_chars": len(text) if isinstance(text, str) else None,
        "right": None,
    }
    if reply.get("error"):
        return {**grade, "met": None, "shown": None}
    if not isinstance(text, str) or reply.get("finish_reason") != "stop":
        return {**grade, "met": False, "shown": 0}
    if item["stratum"] == "ifeval":
        followed = follows(expected, text)
        return {**grade, "met": all(followed), "shown": sum(followed), "followed": followed}
    if item["stratum"] == "trail":
        found = {
            key: _labelled(text, "final" if key == "final" else rf"step[ \t]+{key}", r"-?\d+") for key in expected
        }
        correct = [bool(found[key]) and int(found[key][-1]) == value for key, value in expected.items()]
    else:
        found = {key: _labelled(text, rf"\({key}\)", r"\S.*?") for key in expected}
        correct = [
            bool(found[key])
            and re.search(rf"(?<!\w){re.escape(str(value).lower())}(?!\w)", found[key][-1].lower()) is not None
            for key, value in expected.items()
        ]
    shown = sum(bool(lines) for lines in found.values())
    return {**grade, "met": shown == len(expected), "shown": shown, "right": mean(correct)}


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


def readout(items: list[dict], first: list[dict], second: list[dict]) -> dict:
    """Per stratum and for all items, on the items both collections graded: each side's share of replies that
    met the request, cut-offs and mean visible characters, the second's share less the first's with its interval
    over items, the items only one side met, and the verdict of ``public_math.verdict`` on the pooled difference."""
    a, b = grade(items, first), grade(items, second)
    report = {}
    for name in (*STRATA, "all"):
        ids = [item["item_id"] for item in items if name in (item["stratum"], "all")]
        pairs = {
            item_id: ({**a[item_id], "met": int(a[item_id]["met"])}, {**b[item_id], "met": int(b[item_id]["met"])})
            for item_id in ids
            if item_id in a and item_id in b and a[item_id]["met"] is not None and b[item_id]["met"] is not None
        }
        sides = {}
        for label, index in (("first", 0), ("second", 1)):
            graded = [pair[index] for pair in pairs.values()]
            finished = [g["visible_chars"] for g in graded if not g["cut_off"] and g["visible_chars"] is not None]
            sides[label] = {
                "met": mean(g["met"] for g in graded) if graded else None,
                "cut_off": sum(g["cut_off"] for g in graded),
                "missed_after_a_normal_stop": sum(not g["met"] and not g["cut_off"] for g in graded),
                "mean_visible_chars": mean(finished) if finished else None,
                "mean_generated_tokens": mean(g["tokens"] for g in graded) if graded else None,
            }
        report[name] = {
            "items": len(ids),
            "pairs": len(pairs),
            **sides,
            "met_difference": difference(pairs, "met"),
            "only_first_met": sum(x["met"] and not y["met"] for x, y in pairs.values()),
            "only_second_met": sum(y["met"] and not x["met"] for x, y in pairs.values()),
        }
    pooled = report["all"]["met_difference"]["difference"]
    report["verdict"] = verdict(pooled) if pooled is not None else None
    return report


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
        items = build_items(load(a.ifeval))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        _write(out / "roster.jsonl", items)
        _write(out / "inputs.jsonl", [{"item_id": item["item_id"], "messages": item["messages"]} for item in items])
    elif a.command == "grade":
        _write(Path(a.out), list(grade(load(a.roster), load(a.replies)).values()))
    else:
        report = readout(load(a.roster), load(a.first), load(a.second))
        sys.stdout.write(json.dumps(report, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
