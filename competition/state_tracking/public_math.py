"""Build a guard set from two public math benchmarks, MATH-500 and GSM8K, and grade replies to it by their
final number. The guard looks for a loss on harder questions in an adapter that was trained to write less.

Run: python -m competition.state_tracking.public_math build --math500 test.jsonl --gsm8k test.jsonl --out DIR
     python -m competition.state_tracking.public_math readout --items items.jsonl --first A.jsonl --second B.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from statistics import mean

from .readout import interval_over_sets, load

SOURCES = ("math500", "gsm8k")
INSTRUCTION = "End your reply with the final answer as a single integer."
HARM = -0.10  # a pooled difference in the share right at or under this flags the adapter
CLEAR = -0.04  # a pooled difference at or over this shows no loss the screen can see
INTEGER = re.compile(r"-?\d+")
# A number as a reply writes it: thousands separated by commas or not, an optional decimal part, and a minus
# sign only where it cannot be a subtraction.
NUMBER = re.compile(r"(?:(?<![\w)])-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def final_number(text: str) -> Decimal | None:
    """The last number written in ``text``, or None when it holds none."""
    found = NUMBER.findall(text.replace("−", "-"))
    return Decimal(found[-1].replace(",", "")) if found else None


def is_right(item: dict, reply: dict) -> bool | None:
    """Whether the text of ``reply`` ends on the item's number and the reply ended normally. None for a failed
    request. A reply cut off at the token limit is wrong."""
    if reply.get("error"):
        return None
    text = reply.get("response")
    if not isinstance(text, str) or reply.get("finish_reason") != "stop":
        return False
    return final_number(text) == Decimal(item["expected"])


def candidates(source: str, rows: list[dict]) -> list[dict]:
    """The problems of ``rows`` whose answer is an integer, as (key, problem, expected) records. A MATH-500 row
    is keyed by its ``unique_id`` and a GSM8K row by its ``index`` in the test file. Raises on another source."""
    if source == "math500":
        found = [(row["unique_id"], row["problem"], row["answer"].strip()) for row in rows]
    elif source == "gsm8k":
        found = [(str(row["index"]), row["question"], row["answer"].split("####")[-1]) for row in rows]
    else:
        raise ValueError(f"no source named {source!r}; the sources are {SOURCES}")
    records = [
        {"key": key, "problem": problem, "expected": answer.strip().replace(",", "")} for key, problem, answer in found
    ]
    return [record for record in records if INTEGER.fullmatch(record["expected"])]


def rank(item_id: str) -> str:
    """The order of selection: the SHA-256 of an item's id, so that no reading of a problem chooses it."""
    return hashlib.sha256(item_id.encode()).hexdigest()


def place(item_id: str) -> str:
    """The order of the item file: a second hash of the id. Ordering by ``rank`` would put the source with the
    larger pool first, since its chosen items have the smaller hashes."""
    return rank(f"order of {item_id}")


def build_items(rows_by_source: dict[str, list[dict]], counts: dict[str, int]) -> list[dict]:
    """``counts[source]`` items from each source, the first by ``rank`` among its integer-answer problems, then
    all of them in ``place`` order so that a run stopped early leaves both sources. Raises when a source holds
    fewer such problems than asked."""
    items = []
    for source, rows in rows_by_source.items():
        pool = candidates(source, rows)
        if len(pool) < counts[source]:
            raise ValueError(f"{source} holds {len(pool)} integer-answer problems, fewer than {counts[source]}")
        for record in sorted(pool, key=lambda record: rank(f"{source}/{record['key']}"))[: counts[source]]:
            item_id = f"{source}/{record['key']}"
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": f"{record['problem']}\n\n{INSTRUCTION}"},
            ]
            items.append({"item_id": item_id, "source": source, "expected": record["expected"], "messages": messages})
    return sorted(items, key=lambda item: place(item["item_id"]))


def selection(items: list[dict]) -> list[dict]:
    """What the repository keeps of ``items``: each id, its source and the SHA-256 of its request, with no text
    of a problem and no answer."""
    return [
        {
            "item_id": item["item_id"],
            "source": item["source"],
            "request_sha256": hashlib.sha256(item["messages"][-1]["content"].encode()).hexdigest(),
        }
        for item in items
    ]


def grade(items: list[dict], replies: list[dict]) -> dict[str, dict]:
    """Each reply by item id: whether it is right (None for a failed request), whether it ended normally and its
    generated tokens. Raises on a reply to an unknown item and on two replies to one item."""
    known = {item["item_id"]: item for item in items}
    grades = {}
    for reply in replies:
        item_id = reply["item_id"]
        if item_id not in known:
            raise ValueError(f"a reply names {item_id!r}, which the item file does not hold")
        if item_id in grades:
            raise ValueError(f"two replies for {item_id!r}")
        grades[item_id] = {
            "right": is_right(known[item_id], reply),
            "finished": reply.get("finish_reason") == "stop",
            "tokens": reply.get("completion_tokens"),
        }
    return grades


def by_source(items: list[dict], replies: list[dict]) -> dict[str, dict]:
    """Per source and for all items: the items, the graded and failed replies, the share right, the replies cut
    off at the token limit and the mean generated tokens of a graded reply."""
    grades = grade(items, replies)
    report = {}
    for name in (*SOURCES, "all"):
        ids = [item["item_id"] for item in items if name in (item["source"], "all")]
        graded = [grades[item_id] for item_id in ids if item_id in grades and grades[item_id]["right"] is not None]
        report[name] = {
            "items": len(ids),
            "graded": len(graded),
            "failed": sum(item_id in grades and grades[item_id]["right"] is None for item_id in ids),
            "right": mean(g["right"] for g in graded) if graded else None,
            "cut_off": sum(not g["finished"] for g in graded),
            "mean_generated_tokens": mean(g["tokens"] for g in graded) if graded else None,
        }
    return report


def difference(pairs: dict[str, tuple[dict, dict]], field: str) -> dict:
    """The mean of ``field`` in the second reply less the first over ``pairs``, with its interval over items."""
    by_item = {item_id: [second[field] - first[field]] for item_id, (first, second) in pairs.items()}
    values = [value for (value,) in by_item.values()]
    return {"difference": mean(values) if values else None, "interval": interval_over_sets(by_item)}


def paired(items: list[dict], first: list[dict], second: list[dict]) -> dict[str, dict]:
    """Per source and for all items, on the items both collections graded: how many there are, the second's
    share right and generated tokens less the first's with intervals over items, the items only one side got
    right, and the same two differences among the pairs in which both replies ended normally."""
    a, b = grade(items, first), grade(items, second)
    report = {}
    for name in (*SOURCES, "all"):
        ids = [item["item_id"] for item in items if name in (item["source"], "all")]
        pairs = {
            item_id: (a[item_id], b[item_id])
            for item_id in ids
            if item_id in a and item_id in b and a[item_id]["right"] is not None and b[item_id]["right"] is not None
        }
        finished = {item_id: pair for item_id, pair in pairs.items() if pair[0]["finished"] and pair[1]["finished"]}
        report[name] = {
            "items": len(ids),
            "pairs": len(pairs),
            "right": difference(pairs, "right"),
            "generated_tokens": difference(pairs, "tokens"),
            "only_first_right": sum(x["right"] and not y["right"] for x, y in pairs.values()),
            "only_second_right": sum(y["right"] and not x["right"] for x, y in pairs.values()),
            "pairs_both_finished": len(finished),
            "right_both_finished": difference(finished, "right"),
            "generated_tokens_both_finished": difference(finished, "tokens"),
        }
    return report


def verdict(pooled_difference: float) -> str:
    """The screen's reading of the pooled difference in the share right, the second collection less the first."""
    if pooled_difference <= HARM:
        return "harm flagged"
    return "no loss seen" if pooled_difference >= CLEAR else "inconclusive"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write items.jsonl and selection.jsonl into a directory")
    build.add_argument("--math500", required=True, help="test.jsonl of HuggingFaceH4/MATH-500")
    build.add_argument("--gsm8k", required=True, help="GSM8K's main test split as JSON lines: index, question, answer")
    build.add_argument("--n-math500", type=int, default=30)
    build.add_argument("--n-gsm8k", type=int, default=20)
    build.add_argument("--out", required=True)
    read = commands.add_parser("readout", help="compare two reply files on one item file")
    read.add_argument("--items", required=True)
    read.add_argument("--first", required=True, help="replies of the untrained release")
    read.add_argument("--second", required=True, help="replies of the adapter")
    a = ap.parse_args()

    if a.command == "build":
        rows = {"math500": load(a.math500), "gsm8k": load(a.gsm8k)}
        items = build_items(rows, {"math500": a.n_math500, "gsm8k": a.n_gsm8k})
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name, records in (("items.jsonl", items), ("selection.jsonl", selection(items))):
            blob = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
            (out / name).write_text(blob)
            sys.stdout.write(
                f"{len(records)} rows -> {out / name}, sha256 {hashlib.sha256(blob.encode()).hexdigest()}\n"
            )
        pools = {source: len(candidates(source, source_rows)) for source, source_rows in rows.items()}
        sys.stdout.write(f"integer-answer problems by source: {pools} of { {s: len(r) for s, r in rows.items()} }\n")
        return
    items, first, second = load(a.items), load(a.first), load(a.second)
    report = {
        "first": by_source(items, first),
        "second": by_source(items, second),
        "paired": paired(items, first, second),
    }
    pooled = report["paired"]["all"]["right"]["difference"]
    report["verdict"] = verdict(pooled) if pooled is not None else None
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
