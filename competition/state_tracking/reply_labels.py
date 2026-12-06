"""Rewrite the labels of a dataset baked by Halo's prepare_dataset.py so that each row trains its whole reply:
the reasoning, the answer and the end of the turn.

Halo's completion mask starts at the last message opener of a row. A reply with reasoning holds two messages,
so the baked labels cover its answer alone, about five tokens, and a model trained on them learns nothing about
what it writes before the answer.
Run in the Halo image:
  python -m competition.state_tracking.reply_labels --dataset BAKED --out DIR --model SNAPSHOT
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

IGNORED = -100  # the label value the loss skips
MESSAGE = "<|message_model|>"
THINKING = "<|content_thinking|>"
METADATA = "metadata.json"


def whole_reply_labels(input_ids: list[int], message: int, thinking: int) -> list[int]:
    """Labels that train every token after the opener of the row's first model message, which has to be a
    thinking message. The two opener tokens stay untrained, so training does not move the model's choice of
    whether to open on reasoning. Raises on a row with no model message or one that opens on anything else."""
    if message not in input_ids:
        raise ValueError("the row holds no model message")
    start = input_ids.index(message)
    if input_ids[start + 1 : start + 2] != [thinking]:
        raise ValueError("the row's reply does not open on a thinking message")
    return [IGNORED] * (start + 2) + input_ids[start + 2 :]


def main() -> None:
    from datasets import load_from_disk  # noqa: PLC0415  datasets exists only in the Halo image
    from transformers import AutoTokenizer  # noqa: PLC0415  transformers exists only in the Halo image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="a directory written by prepare_dataset.py (unpacked rows)")
    ap.add_argument("--out", required=True, help="the directory to write; must not exist")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    a = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(a.model)
    message, thinking = (tokenizer.convert_tokens_to_ids(token) for token in (MESSAGE, THINKING))
    splits = load_from_disk(a.dataset)
    relabeled = splits.map(
        lambda row: {"labels": whole_reply_labels(row["input_ids"], message, thinking)},
        load_from_cache_file=False,
        desc="labeling whole replies",
    )
    relabeled.save_to_disk(a.out)
    shutil.copy2(Path(a.dataset) / METADATA, Path(a.out) / METADATA)
    for name, split in relabeled.items():
        before = sum(sum(label != IGNORED for label in row) for row in splits[name]["labels"])
        after = sum(sum(label != IGNORED for label in row) for row in split["labels"])
        sys.stdout.write(
            f"{name}: {len(split)} rows, trained tokens {before} -> {after} ({after / len(split):.1f} a row)\n"
        )


if __name__ == "__main__":
    main()
