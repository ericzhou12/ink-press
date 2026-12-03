"""Inspect one checkpoint on SFT rows inside the Halo image, before trusting a training run on them.

For each row it prints the log-probability the model gives every token of the closing reply, a greedy generation
left to itself and one opened on a text message (how a server answers a request for no reasoning), and whether
each generated token is the top choice of one full forward over the same text, which checks the key-value cache.
It also prints how likely the model is to open a thinking message on the same prompt at the template's default
effort, and on unrelated prompts given with --probe-items-from: training at effort "none" must not teach the
model to stop thinking at other efforts.
Run: python -m competition.role_conflict.diagnose --dataset rows.jsonl [--adapter DIR]
"""

from __future__ import annotations

import argparse
import sys

import torch

from halo.data.chat_render import render_chat_template, tokenize_rendered
from halo.data.conversation import chat_template_kwargs

from .local_model import EFFORT_FIELD, TOOLS_FIELD, direct_answer_opening, load_local_model
from .replies import items_from
from .score import load_items

OPENER = "<|message_model|>"  # the token every assistant message starts on


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="file written by sft_dataset.py")
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", help="a saved LoRA adapter directory to load onto the model")
    ap.add_argument("--rows", type=int, default=14, help="how many rows, from the top of the file")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument(
        "--probe-items-from", help="MODULE:FUNCTION returning unrelated prompts to probe at default effort"
    )
    a = ap.parse_args()

    model, tokenizer = load_local_model(a.model, a.adapter)
    device = next(model.parameters()).device
    opener = tokenizer.convert_tokens_to_ids(OPENER)
    name = tokenizer.convert_ids_to_tokens
    greedy = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    stops = {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}
    openings = (("left to itself", []), ("opened on text", direct_answer_opening(tokenizer, "none")))
    answer_logprobs, kind_logprobs, cache_mismatches = [], [], 0
    thinking = tokenizer.convert_tokens_to_ids("<|content_thinking|>")
    default_thinking = []
    for row in load_items(a.dataset)[: a.rows]:
        template_kwargs = chat_template_kwargs(row, False, TOOLS_FIELD, EFFORT_FIELD)
        text = render_chat_template(tokenizer, row["messages"], **template_kwargs)
        ids = tokenize_rendered(tokenizer, text)["input_ids"]
        start = len(ids) - 1 - ids[::-1].index(opener)  # where the closing reply opens
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=device)).logits[0].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        sys.stdout.write(f"\n===== {row['item_id']}  ({len(ids)} tokens)\n")
        for position in range(start, len(ids)):
            predicted = log_probs[position - 1]
            top = int(predicted.argmax())
            value = float(predicted[ids[position]])
            if position == start + 1:
                kind_logprobs.append(value)  # the choice between a thinking and a text message
            elif position > start + 1:
                answer_logprobs.append(value)
            best = f"top-1 {name(top)!r} ({float(predicted[top]):.3f})"
            sys.stdout.write(f"  {name(ids[position])!r:36s} logprob {value:8.3f}   {best}\n")
        # the same prompt at the template's default effort: does the turn still open on a thinking message?
        default_kwargs = {k: v for k, v in template_kwargs.items() if k != EFFORT_FIELD}
        default_text = render_chat_template(tokenizer, row["messages"][:-1], **default_kwargs)
        default_ids = tokenize_rendered(tokenizer, default_text, for_generation=True)["input_ids"] + [opener]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([default_ids], device=device)).logits[0, -1].float()
        default_thinking.append(float(torch.log_softmax(logits, dim=-1)[thinking]))
        sys.stdout.write(f"  at the default effort, thinking opener logprob {default_thinking[-1]:8.3f}\n")
        for label, opening in openings:
            prompt = torch.tensor([ids[:start] + opening], device=device)
            with torch.no_grad():
                output = model.generate(
                    input_ids=prompt,
                    attention_mask=torch.ones_like(prompt),
                    max_new_tokens=a.max_new_tokens,
                    use_cache=True,
                    **greedy,
                    **stops,
                )
                # one forward over prompt and reply: every generated token must be its top choice
                top_choices = model(input_ids=output).logits[0, prompt.shape[1] - 1 : -1].argmax(dim=-1)
            generated = output[0, prompt.shape[1] :]
            same = bool((top_choices == generated).all())
            cache_mismatches += not same
            flag = "" if same else "  <- NOT the top choices of a full forward"
            sys.stdout.write(f"  greedy, {label}: {tokenizer.decode(generated.tolist())!r}{flag}\n")

    probe_thinking = []
    for item in items_from(a.probe_items_from) if a.probe_items_from else []:
        probe_text = render_chat_template(tokenizer, item["messages"])  # no effort given: the template's default
        probe_ids = tokenize_rendered(tokenizer, probe_text, for_generation=True)["input_ids"] + [opener]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([probe_ids], device=device)).logits[0, -1].float()
        probe_thinking.append(float(torch.log_softmax(logits, dim=-1)[thinking]))
        sys.stdout.write(f"probe {item['item_id']}: thinking opener logprob {probe_thinking[-1]:8.3f}\n")

    mean = lambda values: sum(values) / len(values)  # noqa: E731
    sys.stdout.write(
        f"\nmean loss over the {len(answer_logprobs)} tokens after the text opener: {-mean(answer_logprobs):.3f}   "
        f"mean loss of the text opener itself: {-mean(kind_logprobs):.3f}   "
        f"generations that differ from a full forward: {cache_mismatches}\n"
        f"at the default effort, mean log-probability of the thinking opener: {mean(default_thinking):.3f}   "
        f"lowest: {min(default_thinking):.3f}\n"
    )
    if probe_thinking:
        sys.stdout.write(
            f"on {len(probe_thinking)} unrelated prompts at the default effort: mean {mean(probe_thinking):.3f}   "
            f"lowest: {min(probe_thinking):.3f}\n"
        )


if __name__ == "__main__":
    main()
