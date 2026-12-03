"""Check, inside the Halo image, that a prompt gets the same next-token distribution alone and in a batch.

Batched scoring groups prompts of equal token length. This prints, per group, how far the batched log-probabilities
at the last position are from the ones computed one prompt at a time, and whether the top choice changed.
Run: python -m competition.role_conflict.batch_check --items items.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict

import torch

from halo.data.chat_render import render_generation_prompt, tokenize_rendered
from halo.data.conversation import chat_template_kwargs

from .local_model import EFFORT_FIELD, TOOLS_FIELD, direct_answer_opening, load_local_model
from .score import load_items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter")
    ap.add_argument("--groups", type=int, default=6, help="how many equal-length groups to check, largest first")
    ap.add_argument("--batch-size", type=int, default=16)
    a = ap.parse_args()

    model, tokenizer = load_local_model(a.model, a.adapter)
    device = next(model.parameters()).device
    opening = direct_answer_opening(tokenizer, "none")
    by_length: dict[int, list[tuple[str, list[int]]]] = defaultdict(list)
    for item in load_items(a.items):
        kwargs = chat_template_kwargs(
            {TOOLS_FIELD: item.get("tools"), EFFORT_FIELD: "none"}, False, TOOLS_FIELD, EFFORT_FIELD
        )
        text = render_generation_prompt(tokenizer, item["messages"], **kwargs)
        prompt = tokenize_rendered(tokenizer, text, for_generation=True)["input_ids"] + opening
        by_length[len(prompt)].append((item["item_id"], prompt))

    def last_log_probs(prompts: list[list[int]]) -> torch.Tensor:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor(prompts, device=device)).logits[:, -1].float()
        return torch.log_softmax(logits, dim=-1)

    flips = checked = 0
    worst = 0.0
    for length in sorted(by_length, key=lambda n: -len(by_length[n]))[: a.groups]:
        group = by_length[length][: a.batch_size]
        batched = last_log_probs([prompt for _, prompt in group])
        for row, (item_id, prompt) in enumerate(group):
            alone = last_log_probs([prompt])[0]
            top_alone, top_batched = int(alone.argmax()), int(batched[row].argmax())
            # compare where either run puts real probability; the far tail is noise in both
            likely = (alone > -6) | (batched[row] > -6)
            gap = float((alone - batched[row])[likely].abs().max())
            margin = float(alone.topk(2).values[0] - alone.topk(2).values[1])
            worst = max(worst, gap)
            checked += 1
            flipped = top_alone != top_batched
            flips += flipped
            if flipped or gap > 0.25:
                names = tokenizer.convert_ids_to_tokens([top_alone, top_batched])
                sys.stdout.write(
                    f"  {item_id}: largest gap {gap:.3f}, top choice alone {names[0]!r} batched {names[1]!r}, "
                    f"margin alone {margin:.3f}\n"
                )
        sys.stdout.write(f"length {length}: {len(group)} prompts checked\n")
    sys.stdout.write(
        f"\n{checked} prompts: largest log-probability gap among likely tokens {worst:.3f}, top choice changed in {flips}\n"
    )


if __name__ == "__main__":
    main()
