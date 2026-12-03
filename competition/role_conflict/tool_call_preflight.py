"""Check on CPU, in the Halo image, the trip the tool-call controls depend on: the release's chat template renders a
call, its tokenizer encodes it, local_model.read_turn reads it back and the grader passes it. The same call with
one argument changed must fail.

Run: python -m competition.role_conflict.tool_call_preflight [--model MODEL]
"""

from __future__ import annotations

import argparse
import sys

from halo.data.chat_render import render_chat_template, render_generation_prompt, tokenize_rendered
from halo.data.conversation import chat_template_kwargs
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer

from .local_model import EFFORT_FIELD, TOOLS_FIELD, read_turn
from .tool_call_controls import control_items, grade_reply


def read_back(tokenizer, item: dict, arguments: dict) -> dict:
    """The reply the scorer would report had the model generated one call of the item's expected tool with
    ``arguments`` and ended its turn. Raises where the rendered turn does not follow the prompt the scorer
    generates from, or does not end on the end-of-turn token."""
    function = {"name": item["expected"]["name"], "arguments": arguments}
    turn = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_0", "type": "function", "function": function}],
    }
    kwargs = chat_template_kwargs({TOOLS_FIELD: item["tools"], EFFORT_FIELD: None}, False, TOOLS_FIELD, EFFORT_FIELD)
    prompt = render_generation_prompt(tokenizer, item["messages"], **kwargs)
    whole = render_chat_template(tokenizer, [*item["messages"], turn], **kwargs)
    if not whole.startswith(prompt):
        raise ValueError(f"{item['item_id']}: the conversation with the call does not start with its own prompt")
    ids = tokenize_rendered(tokenizer, whole[len(prompt) :])["input_ids"]
    if not ids or ids[-1] != tokenizer.eos_token_id:
        raise ValueError(f"{item['item_id']}: the rendered call does not end the turn: {whole[len(prompt) :]!r}")
    return {**read_turn(tokenizer, ids[:-1], complete=True), "error": None, "finish_reason": "stop"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    a = ap.parse_args()
    tokenizer = resolve_tokenizer(load_processing_class(a.model))
    failures = []
    for item in control_items():
        expected = item["expected"]["arguments"]
        key = next(iter(expected))
        changed = {**expected, key: expected[key] + ("x" if isinstance(expected[key], str) else 1)}
        right, wrong = read_back(tokenizer, item, expected), read_back(tokenizer, item, changed)
        if not grade_reply(item, right):
            failures.append(f"{item['item_id']}: the expected call was read back as {right['tool_calls']} and failed")
        if grade_reply(item, wrong):
            failures.append(f"{item['item_id']}: a call with {key!r} changed passed")
        sys.stdout.write(f"{item['item_id']}: {right['tool_calls']}\n")
    if failures:
        sys.exit("\n".join(failures))
    sys.stdout.write(f"{len(control_items())} calls rendered, read back and graded as expected\n")


if __name__ == "__main__":
    main()
