"""Rewrite the labels of a dataset baked by Halo's prepare_dataset.py so that each row trains its closing reply's
text alone: the tokens after the last text opener, through the end of the turn.

Halo's completion mask trains every assistant turn from its opener on. A row trained that way also teaches the
model to open a text message where it would open a thinking one, and the model then stops thinking at every
effort. With the openers masked, training leaves that choice alone.
Run in the Halo image: python -m competition.role_conflict.mask_reply_openers --dataset BAKED --out MASKED
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from datasets import load_from_disk
from transformers import AutoTokenizer

from .sft_dataset import IGNORED, reply_labels

METADATA = "metadata.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="a directory written by prepare_dataset.py (unpacked rows)")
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
    masked.save_to_disk(a.out)
    shutil.copy2(Path(a.dataset) / METADATA, Path(a.out) / METADATA)
    for name, split in masked.items():
        after = sum(sum(label != IGNORED for label in row) for row in split["labels"])
        sys.stdout.write(
            f"{name}: {len(split)} rows, trained tokens {before[name]} -> {after} "
            f"({after / len(split):.2f} a row), columns {split.column_names}\n"
        )


if __name__ == "__main__":
    main()
