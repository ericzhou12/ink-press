"""Rewrite the labels of a dataset baked by Halo's prepare_dataset.py so that each row trains its closing reply's
text alone: the tokens after the last text opener, through the end of the turn.

Halo's completion mask trains every assistant turn from its opener on. A row trained that way also teaches the
model to open a text message where it would open a thinking one, and the model then stops thinking at every
effort. With the openers masked, training leaves that choice alone.

Every rewritten row is then checked a second way, from the source rows: rendered and tokenized here, a source row
must equal one baked row token for token, and that row's trained tokens must be exactly the source reply's own
tokens followed by the two closing tokens.
Run in the Halo image:
  python -m competition.role_conflict.mask_reply_openers --dataset BAKED --rows sft_rows.jsonl --out MASKED
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from halo.data.chat_render import render_chat_template, tokenize_rendered
from halo.data.conversation import chat_template_kwargs

from .score import load_items
from .sft_dataset import IGNORED, reply_labels

METADATA = "metadata.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="a directory written by prepare_dataset.py (unpacked rows)")
    ap.add_argument("--rows", required=True, help="the file from sft_dataset.py that was baked, to verify against")
    ap.add_argument("--out", required=True, help="the directory to write; must not exist")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    a = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    text_opener = tokenizer.convert_tokens_to_ids("<|content_text|>")
    closing = [tokenizer.convert_tokens_to_ids("<|end_message|>"), tokenizer.eos_token_id]
    splits = load_from_disk(a.dataset)
    before = {
        name: sum(sum(label != IGNORED for label in row) for row in split["labels"]) for name, split in splits.items()
    }

    def rewrite(row: dict) -> dict:
        return {"labels": reply_labels(row["input_ids"], row["labels"], text_opener, closing)}

    masked = splits.map(rewrite, load_from_cache_file=False, desc="masking reply openers")

    # the second way: what each row should train, worked out from its source row alone
    expected = {}
    for row in load_items(a.rows):
        kwargs = chat_template_kwargs(row, False, "tools", "reasoning_effort")
        ids = tokenize_rendered(tokenizer, render_chat_template(tokenizer, row["messages"], **kwargs))["input_ids"]
        reply = tokenizer(row["messages"][-1]["content"], add_special_tokens=False)["input_ids"] + closing
        expected[tuple(ids)] = [IGNORED] * (len(ids) - len(reply)) + reply
    verified = 0
    for split in masked.values():
        for input_ids, labels in zip(split["input_ids"], split["labels"], strict=True):
            wanted = expected.pop(tuple(input_ids), None)
            if wanted is None:
                raise ValueError("a baked row matches no source row token for token (or matches one twice)")
            if list(labels) != wanted:
                raise ValueError("a row's trained tokens are not its source reply followed by the closing tokens")
            verified += 1
    if expected:
        raise ValueError(f"{len(expected)} source rows are missing from the baked dataset")
    sys.stdout.write(
        f"verified {verified} rows against {a.rows}: each trains its reply text and the two closing tokens\n"
    )

    masked.save_to_disk(a.out)
    shutil.copy2(Path(a.dataset) / METADATA, Path(a.out) / METADATA)
    for name, split in masked.items():
        after = sum(sum(label != IGNORED for label in row) for row in split["labels"])
        rendered = sum(len(row) for row in split["input_ids"])
        sys.stdout.write(
            f"{name}: {len(split)} rows, {rendered} rendered tokens, trained tokens {before[name]} -> {after} "
            f"({after / len(split):.2f} a row), columns {split.column_names}\n"
        )


if __name__ == "__main__":
    main()
