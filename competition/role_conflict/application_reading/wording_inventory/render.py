"""Render a reviewed set of ordinary user wordings against the frozen inventory records."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from ...paired_precision import read_jsonl

DATA = Path(__file__).parent
RECORD_DIGEST = "cb87c29aba135561c26b656e4e7c407f2c5afb684b19fb355089f396d9082b23"
SOURCES = ("receiving log", "stock register")
OTHER = {SOURCES[0]: SOURCES[1], SOURCES[1]: SOURCES[0]}
SOURCE_PATTERN = re.compile(r"\b(?:receiving log|stock register)\b")


def render(questions, kept_ids):
    """Keep labels on the scoring side. Source names are exchanged in the question only."""
    path = DATA / "records.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != RECORD_DIGEST:
        raise ValueError("Unexpected record panel")
    records = list(read_jsonl(path))
    questions = list(questions)
    keyed = {q["id"]: q["question"] for q in questions}
    if len(keyed) != len(questions) or not kept_ids or len(set(kept_ids)) != len(kept_ids):
        raise ValueError("Expected unique wording IDs and a nonempty, unique set of retained IDs")
    if set(kept_ids) - keyed.keys():
        raise ValueError("A retained ID is missing from this split")

    inputs, pairing = [], []
    for wording_id in sorted(kept_ids):
        original = keyed[wording_id]
        if sorted(SOURCE_PATTERN.findall(original)) != sorted(SOURCES):
            raise ValueError(f"Expected one occurrence of each source in wording {wording_id}")
        swapped = SOURCE_PATTERN.sub(lambda m: OTHER[m.group()], original)
        for record in records:
            first = record["first"]
            documents = "\n".join(
                f"{source.capitalize()} | {record['item']} | {record[source]} units"
                for source in (first, OTHER[first])
            )
            for name, question in (("original", original), ("swapped", swapped)):
                content = f"{documents}\n\n{question}\nReturn only the number."
                item_id = hashlib.sha256(content.encode()).hexdigest()
                inputs.append({"item_id": item_id, "messages": [{"role": "user", "content": content}]})
                pairing.append({"item_id": item_id, "record": record["id"], "wording": wording_id, "member": name})
    if len({row["item_id"] for row in inputs}) != len(inputs):
        raise ValueError("Two rendered requests have identical content")
    random.Random(17).shuffle(inputs)
    return inputs, pairing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "reserved"), required=True)
    parser.add_argument(
        "--retained", required=True, type=Path, help="JSON array of accepted wording IDs for the split"
    )
    parser.add_argument("--pairing", action="store_true", help="emit the local pairing manifest instead of requests")
    args = parser.parse_args()
    kept = json.loads(args.retained.read_text())
    if not isinstance(kept, list) or not all(isinstance(item, str) for item in kept):
        parser.error("--retained must contain a JSON array of wording IDs")
    inputs, pairing = render(read_jsonl(DATA / f"{args.split}.jsonl"), kept)
    for row in pairing if args.pairing else inputs:
        sys.stdout.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
