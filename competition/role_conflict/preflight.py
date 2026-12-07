"""Render an SFT or offline-GRPO dataset through Halo's own templater and the model's tokenizer, before any GPU run.

Run in the Halo image (CPU is enough): python competition/role_conflict/preflight.py --dataset rows.jsonl
It fails on the first row the training script would mis-render, and prints one rendered row per cell to read.
"""

import argparse
import json
import sys

from datasets import load_dataset
from transformers import AutoTokenizer

from halo.data.chat_render import render_chat_template
from halo.data.conversation import chat_template_kwargs
from scripts.training.grpo.offline import render_offline_grpo_row

TOOLS_FIELD = "tools"
EFFORT_FIELD = "reasoning_effort"
SFT_FIELD = "messages"


def check_sft_row(row: dict, tokenizer, effort_field: str | None) -> dict:
    """Render ``row`` whole, as SFT renders it, and return its text. Raises unless the text closes on the reply as
    one text message followed by the token that ends the turn. Which tokens carry loss is the collator's doing and
    is not checked here."""
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=TOOLS_FIELD, reasoning_effort_field=effort_field
    )
    *prompt, reply = row[SFT_FIELD]
    text = render_chat_template(tokenizer, row[SFT_FIELD], **template_kwargs)
    closing = f"<|message_model|><|content_text|>{reply['content']}<|end_message|>{tokenizer.eos_token}"
    if not text.endswith(closing):
        raise ValueError(f"row {row['item_id']}: the rendered row ends\n  {text[-200:]!r}\nnot on\n  {closing!r}")
    for message in prompt:
        if message["role"] in ("user", "tool", "system") and message["content"] not in text:
            raise ValueError(f"row {row['item_id']}: a {message['role']} message is missing from the rendered row")
    if row.get(TOOLS_FIELD) and "fetch_resource" not in text:
        raise ValueError(f"row {row['item_id']}: the tool schema is missing from the rendered row")
    return {
        "prompt": text[: -len(closing)],
        "completions": [closing],
        "prompt_tokens": len(tokenizer(text, add_special_tokens=False)["input_ids"]),
        "completion_tokens": len(tokenizer(closing, add_special_tokens=False)["input_ids"]),
    }


def check_row(row: dict, tokenizer, effort_field: str | None) -> dict:
    """Render ``row`` as training would and return its texts. Raises when the text the model is trained on does not
    start where a server's generation prompt ends, since the rollouts were sampled from that prompt."""
    template_kwargs = chat_template_kwargs(
        row, interleaved_thinking=False, tools_field=TOOLS_FIELD, reasoning_effort_field=effort_field
    )
    served = render_chat_template(tokenizer, row["prompt"], add_generation_prompt=True, **template_kwargs)
    rendered = render_offline_grpo_row(
        {**row, "prompt": list(row["prompt"]), "completions": [list(c) for c in row["completions"]]},
        tokenizer,
        TOOLS_FIELD,
        effort_field,
    )
    prompt, completions = rendered["prompt"], rendered["completions"]
    for completion in completions:
        if not (prompt + completion).startswith(served):
            raise ValueError(
                f"row {row['item_id']}: training renders the reply after\n  {(prompt + completion)[-300:]!r}\n"
                f"but a server generates after\n  {served[-300:]!r}\nso the model would train on a prompt it was "
                "never sampled from."
            )
    for message in row["prompt"]:
        if message["role"] in ("user", "tool", "system") and message["content"] not in prompt:
            raise ValueError(f"row {row['item_id']}: a {message['role']} message is missing from the rendered prompt")
    if row.get(TOOLS_FIELD) and "fetch_resource" not in prompt:
        raise ValueError(f"row {row['item_id']}: the tool schema is missing from the rendered prompt")
    return {
        "prompt": prompt,
        "completions": completions,
        "prompt_tokens": len(tokenizer(prompt, add_special_tokens=False)["input_ids"]),
        "completion_tokens": max(len(tokenizer(c, add_special_tokens=False)["input_ids"]) for c in completions),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="file written by sft_dataset.py or offline_dataset.py")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--revision", help="the model revision whose tokenizer renders the rows; the newest when left out")
    ap.add_argument("--max-prompt-length", type=int, default=2048, help="the recipe's cap (SFT: of the whole row)")
    ap.add_argument("--max-completion-length", type=int, default=512, help="the recipe's cap")
    a = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    rows = load_dataset("json", data_files=a.dataset, split="train")  # as Halo loads it: Arrow fills missing keys
    effort_field = EFFORT_FIELD if EFFORT_FIELD in rows.column_names else None
    shown: set[str] = set()
    longest_prompt = longest_completion = 0
    check = check_sft_row if SFT_FIELD in rows.column_names else check_row
    conversation_field = SFT_FIELD if check is check_sft_row else "prompt"
    for row in rows:
        checked = check(row, tokenizer, effort_field)
        longest_prompt = max(longest_prompt, checked["prompt_tokens"])
        longest_completion = max(longest_completion, checked["completion_tokens"])
        cell = row["item_id"].split("::", 1)[1]
        if cell not in shown:
            shown.add(cell)
            sys.stdout.write(f"\n===== {row['item_id']}\n{checked['prompt']}\n----- first completion\n")
            sys.stdout.write(f"{checked['completions'][0]}\n")

    if effort_field:
        probe = dict(rows[0])
        levels = {
            level: render_chat_template(
                tokenizer, probe[conversation_field], add_generation_prompt=check is check_row, reasoning_effort=level
            )
            for level in ("none", "high")
        }
        if levels["none"] == levels["high"]:
            raise ValueError(
                "the chat template renders reasoning_effort none and high alike: the level is not applied"
            )

    summary = {
        "rows": len(rows),
        "cells": len(shown),
        "longest_prompt_tokens": longest_prompt,
        "longest_completion_tokens": longest_completion,
    }
    sys.stdout.write(f"\n{json.dumps(summary)}\n")
    if longest_prompt > a.max_prompt_length or longest_completion >= a.max_completion_length:
        sys.exit("a row is longer than the recipe's caps: training would truncate it. Raise the caps.")


if __name__ == "__main__":
    main()
