"""Check that the E1 processor sends the same prompt tokens to the model."""

import hashlib
import json


def check_prompts(loader, model, adapter, items):
    base = loader.resolve_tokenizer(loader.load_processing_class(model))
    candidate = loader.resolve_tokenizer(loader.load_processing_class(adapter))
    if base is None or candidate is None:
        raise ValueError("The base and E1 both need a tokenizer")
    effort = loader.DIRECT_ANSWER_EFFORT
    base_opening = loader.direct_answer_opening(base, effort)
    candidate_opening = loader.direct_answer_opening(candidate, effort)
    if base_opening != candidate_opening:
        raise ValueError("The base and E1 have different direct-answer opening tokens")
    endings = ("<|content_model_end_sampling|>", "<|endoftext|>")
    if [base.convert_tokens_to_ids(t) for t in endings] != [candidate.convert_tokens_to_ids(t) for t in endings]:
        raise ValueError("The base and E1 have different end or padding tokens")

    prompt_rows = []
    for item in items:
        row = {loader.TOOLS_FIELD: item.get("tools"), loader.EFFORT_FIELD: effort}
        kwargs = loader.chat_template_kwargs(row, False, loader.TOOLS_FIELD, loader.EFFORT_FIELD)
        base_text = loader.render_generation_prompt(base, item["messages"], **kwargs)
        candidate_text = loader.render_generation_prompt(candidate, item["messages"], **kwargs)
        base_ids = loader.tokenize_rendered(base, base_text, for_generation=True)["input_ids"]
        candidate_ids = loader.tokenize_rendered(candidate, candidate_text, for_generation=True)["input_ids"]
        if base_ids != candidate_ids:
            raise ValueError(f"Prompt token mismatch for {item['item_id']}")
        prompt_rows.append((item["item_id"], base_ids + base_opening))

    serialized = json.dumps(prompt_rows, separators=(",", ":")).encode()
    return {"matched_prompts": len(prompt_rows), "token_ids_sha256": hashlib.sha256(serialized).hexdigest()}
