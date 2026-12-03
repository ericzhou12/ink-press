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
import json
import sys
from pathlib import Path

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
    ap.add_argument("--record", help="write every per-prompt value, at full precision, to this JSON file")
    a = ap.parse_args()

    model, tokenizer = load_local_model(a.model, a.adapter)
    device = next(model.parameters()).device
    opener = tokenizer.convert_tokens_to_ids(OPENER)
    name = tokenizer.convert_ids_to_tokens
    greedy = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    stops = {"eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id}
    openings = (("left to itself", []), ("opened on text", direct_answer_opening(tokenizer, "none")))
    answer_logprobs, kind_logprobs, cache_mismatches = [], [], []
    thinking = tokenizer.convert_tokens_to_ids("<|content_thinking|>")

    def default_opener(item_id: str, messages: list[dict], template_kwargs: dict) -> dict:
        """What the model would open its turn with on ``messages`` at the template's default effort."""
        rendered = render_chat_template(tokenizer, messages, **template_kwargs)
        ids = tokenize_rendered(tokenizer, rendered, for_generation=True)["input_ids"] + [opener]
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=device)).logits[0, -1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        top = int(log_probs.argmax())
        record = {"item_id": item_id, "top_token_id": top, "top_token": name(top), "thinking_token_id": thinking}
        record |= {"thinking_log_prob": float(log_probs[thinking]), "thinking_is_top": top == thinking}
        sys.stdout.write(
            f"  default effort, {item_id}: top choice {record['top_token']!r} (id {top}), thinking opener id "
            f"{thinking} log-probability {record['thinking_log_prob']!r}\n"
        )
        return record

    trained_prompts, probes = [], []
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
        trained_prompts.append(default_opener(row["item_id"], row["messages"][:-1], default_kwargs))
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
                forward = torch.log_softmax(model(input_ids=output).logits[0, prompt.shape[1] - 1 : -1].float(), -1)
            generated = output[0, prompt.shape[1] :]
            differing = (forward.argmax(dim=-1) != generated).nonzero().flatten().tolist()
            flag = ""
            if differing:
                step = differing[0]  # the first generated token a full forward would not have chosen
                chosen, preferred = int(generated[step]), int(forward[step].argmax())
                mismatch = {"item_id": row["item_id"], "condition": label, "first_differing_step": step}
                mismatch |= {"generated_token": name(chosen), "forward_top_token": name(preferred)}
                mismatch |= {"forward_log_prob_of_generated": float(forward[step, chosen])}
                mismatch |= {"forward_log_prob_of_top": float(forward[step, preferred])}
                cache_mismatches.append(mismatch)
                gap = mismatch["forward_log_prob_of_top"] - mismatch["forward_log_prob_of_generated"]
                flag = (
                    f"  <- step {step}: generated {mismatch['generated_token']!r}, a full forward prefers "
                    f"{mismatch['forward_top_token']!r} by {gap:.4f}"
                )
            sys.stdout.write(f"  greedy, {label}: {tokenizer.decode(generated.tolist())!r}{flag}\n")

    for item in items_from(a.probe_items_from) if a.probe_items_from else []:
        probes.append(default_opener(item["item_id"], item["messages"], {}))

    mean = lambda values: sum(values) / len(values)  # noqa: E731
    sys.stdout.write(
        f"\nmean loss over the {len(answer_logprobs)} tokens after the text opener: {-mean(answer_logprobs):.3f}   "
        f"mean loss of the text opener itself: {-mean(kind_logprobs):.3f}   "
        f"generations that differ from a full forward: {len(cache_mismatches)}\n"
    )
    for label, records in (("the training prompts", trained_prompts), ("the unrelated prompts", probes)):
        if records:
            values = [r["thinking_log_prob"] for r in records]
            sys.stdout.write(
                f"default effort, {label}: thinking opener is the top choice on "
                f"{sum(r['thinking_is_top'] for r in records)} of {len(records)}; "
                f"mean log-probability {mean(values)!r}, lowest {min(values)!r}\n"
            )
    if a.record:
        record = {"model": a.model, "adapter": a.adapter, "dataset": a.dataset, "rows": a.rows}
        record |= {
            "training_prompts_at_default_effort": trained_prompts,
            "unrelated_prompts_at_default_effort": probes,
        }
        record |= {"generations_checked": 2 * len(trained_prompts), "generations_differing": cache_mismatches}
        Path(a.record).parent.mkdir(parents=True, exist_ok=True)
        Path(a.record).write_text(json.dumps(record, indent=1))
        sys.stdout.write(f"record written to {a.record}\n")


if __name__ == "__main__":
    main()
