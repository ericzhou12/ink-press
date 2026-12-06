"""Answer eval items by generating in this process on one GPU, so the scorer runs inside the Halo image with no server.

The model loads as Halo's whole-model path loads it, a saved LoRA adapter goes on as the merge tool puts it on, and
the generated tokens are parsed into the release's messages: text joined with no separator, as hosted servers join it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from typing import NamedTuple

import torch

from halo.checkpoint.format import ROUTER_BALANCING_BIASES_FILE
from halo.checkpoint.tools.adapter_merge import apply_adapter
from halo.data.chat_render import render_generation_prompt, tokenize_rendered
from halo.data.conversation import chat_template_kwargs
from halo.model_loading.dtype import cast_parameters_to_run_dtype, configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from halo.model_loading.tokenizer_setup import load_processing_class, resolve_tokenizer
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.attention.inkling2_relative_flex import warm_inkling2_relative_flex_kernels
from halo.models.attention.selection import resolve_attn_implementation

from .endpoint import Responder

logger = logging.getLogger(__name__)

TOOLS_FIELD = "tools"
EFFORT_FIELD = "reasoning_effort"
# The --extra-body keys a local generation honours; any other would be dropped in silence.
EXTRA_FIELDS = (EFFORT_FIELD,)
# At this effort the turn is opened on a text message before the model generates, as hosted servers answer a request
# for no reasoning: left to itself the release opens a thinking message even at effort 0.
DIRECT_ANSWER_EFFORT = "none"
MAX_NUMERIC_EFFORT = 0.99  # the largest number the release's chat template takes as an effort

# The release's chat template: each message opens on _MESSAGE, names its content kind, ends on _END_MESSAGE, and the
# turn ends on _END_TURN. A tool call carries the tool's name between _MESSAGE and its kind.
_MESSAGE = "<|message_model|>"
_END_MESSAGE = "<|end_message|>"
_END_TURN = "<|content_model_end_sampling|>"
_PAD = "<|endoftext|>"
_CONTENT_KINDS = {
    "<|content_text|>": "text",
    "<|content_thinking|>": "thinking",
    "<|content_invoke_tool_json|>": "tool",
}


class _TurnTokens(NamedTuple):
    message: int
    end_message: int
    end_turn: int
    pad: int
    kinds: dict[int, str]

    @property
    def structural(self) -> set[int]:
        return {self.message, self.end_message, self.end_turn, *self.kinds}


class _Message(NamedTuple):
    kind: str
    text: str
    name: str  # the header of a tool call: the tool's name; empty for text and thinking


def _token_id(tokenizer, token: str) -> int:
    """``token``'s id; raises where the tokenizer does not hold it as one token."""
    token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or tokenizer.convert_ids_to_tokens(token_id) != token:
        raise ValueError(f"The tokenizer holds no single token {token!r}: it is not the Inkling 2 release's.")
    return token_id


def _turn_tokens(tokenizer) -> _TurnTokens:
    return _TurnTokens(
        message=_token_id(tokenizer, _MESSAGE),
        end_message=_token_id(tokenizer, _END_MESSAGE),
        end_turn=_token_id(tokenizer, _END_TURN),
        pad=_token_id(tokenizer, _PAD),
        kinds={_token_id(tokenizer, token): kind for token, kind in _CONTENT_KINDS.items()},
    )


def _parse_turn(ids: list[int], tokens: _TurnTokens, tokenizer, *, complete: bool) -> list[_Message]:
    """The messages ``ids`` (a turn less its end token) hold. A turn cut at the token budget (``complete`` False) keeps
    its last message's partial text. Raises ValueError on tokens that are not a run of messages."""
    structural = tokens.structural
    name = tokenizer.convert_ids_to_tokens
    messages = []
    start = 0
    while start < len(ids):
        if ids[start] != tokens.message:
            raise ValueError(f"token {start} ({name(ids[start])!r}) opens no message")
        kind_at = start + 1
        while kind_at < len(ids) and ids[kind_at] not in tokens.kinds:
            if ids[kind_at] in structural:
                raise ValueError(f"message at token {start} has {name(ids[kind_at])!r} before its content kind")
            kind_at += 1
        if kind_at == len(ids):
            if complete:
                raise ValueError(f"message at token {start} names no content kind")
            break
        kind = tokens.kinds[ids[kind_at]]
        if kind != "tool" and kind_at != start + 1:
            raise ValueError(f"{kind} message at token {start} carries a header, which only a tool call has")
        end = kind_at + 1
        while end < len(ids) and ids[end] != tokens.end_message:
            if ids[end] in structural:
                raise ValueError(f"{kind} message at token {start} holds {name(ids[end])!r}")
            end += 1
        if end == len(ids) and complete:
            raise ValueError(f"the turn ended inside the {kind} message at token {start}")
        text = tokenizer.decode(ids[kind_at + 1 : end], skip_special_tokens=True)
        messages.append(_Message(kind, text, tokenizer.decode(ids[start + 1 : kind_at], skip_special_tokens=True)))
        start = end + 1
    return messages


def read_turn(tokenizer, ids: list[int], *, complete: bool) -> dict:
    """What a generated turn (``ids``, less its end token) holds, as a reply's fields: its text, its reasoning and
    its tool calls, each call as the model wrote it (the header's name and the JSON text of the message). Raises
    ValueError on tokens that are not a run of messages."""
    messages = _parse_turn(ids, _turn_tokens(tokenizer), tokenizer, complete=complete)
    texts = [message.text for message in messages if message.kind == "text"]
    thoughts = [message.text for message in messages if message.kind == "thinking"]
    return {
        "response": "".join(texts) if texts else None,
        "reasoning": "".join(thoughts) if thoughts else None,
        "text_messages": len(texts),
        "tool_calls": [{"name": m.name, "text": m.text} for m in messages if m.kind == "tool"],
    }


def direct_answer_opening(tokenizer, reasoning_effort: str | None) -> list[int]:
    """The tokens that open the model's turn before it generates: a text message at DIRECT_ANSWER_EFFORT, nothing
    at any other effort."""
    if reasoning_effort != DIRECT_ANSWER_EFFORT:
        return []
    return [_token_id(tokenizer, _MESSAGE), _token_id(tokenizer, "<|content_text|>")]


def _sampling_seed(item_id: str, seed: int) -> int:
    """A torch seed for one (item, seed): Python's ``hash`` is salted per process, so it is derived from a digest."""
    return int.from_bytes(hashlib.sha256(f"{item_id}:{seed}".encode()).digest()[:8], "big") & (2**63 - 1)


def load_local_model(model: str, adapter: str | None):
    """The model in bf16 on this process's CUDA device, in eval mode, with ``adapter`` (a saved LoRA directory) on it
    unmerged, and the tokenizer the run rendered with (the adapter's, else the base's). ``model`` is the base release
    or a merged checkpoint directory."""
    if not torch.cuda.is_available():
        raise RuntimeError("The local model generates on CUDA: run it in the Halo image on a GPU host.")
    dtype = torch.bfloat16
    configure_float32_matmul_precision()
    config = resolve_build_config(model, revision=None, trust_remote_code=False)
    # Inkling 2's family spec names inkling2_relative_flex; the patches must precede the build.
    attn_implementation = resolve_attn_implementation(config, None, dtype, sinks_policy=SinksPolicy.LIVE)
    attn_implementation = apply_family_patches(config, attn_implementation)
    loaded = auto_load_model(
        model,
        config=config,
        dtype=dtype,
        attn_implementation=attn_implementation,
        device_map={"": torch.cuda.current_device()},
    )
    # The run cast the fp32-pinned router and message gates to bf16 before training, so the adapter learned over them.
    cast_parameters_to_run_dtype(loaded, dtype)
    finalize_loaded_model(loaded)
    base_processor = load_processing_class(model)
    adapter_processor = None
    if adapter is not None:
        if os.path.isfile(os.path.join(adapter, ROUTER_BALANCING_BIASES_FILE)):
            raise ValueError(
                f"{adapter} carries trained router balancing biases, which an unmerged adapter load does not apply. "
                "Merge it with merge_peft_adapters.py and pass the merged directory as the model."
            )
        adapter_processor = load_processing_class(adapter)
        loaded = apply_adapter(
            adapter, loaded, adapter_processor=adapter_processor, base_processor=base_processor, log=logger.info
        )
    processor = adapter_processor or base_processor
    if processor is None:
        raise OSError(f"Neither {adapter} nor {model} holds a tokenizer.")
    # One process, so Halo's joined warm-up skips it; compiled here, on the main thread, not in the first request.
    warm_inkling2_relative_flex_kernels(loaded, dtype=dtype)
    loaded.eval()
    return loaded, resolve_tokenizer(processor)


def build_local_responder(
    model: str, adapter: str | None, *, temperature: float, max_tokens: int, extra: dict
) -> Responder:
    """A Responder generating one request at a time on this process's GPU. Every request holds a lock, so any
    ``--concurrency`` is safe, and above 1 only queues. Raises on an ``extra`` key it would ignore.
    It does not batch: batch_check.py found the same prompt's next-token log-probabilities up to 4.6 apart between
    a batch of equal-length prompts and the prompt alone, with the top choice changed in 5 of 90."""
    ignored = sorted(set(extra) - set(EXTRA_FIELDS))
    if ignored:
        raise ValueError(f"--extra-body keys {ignored} mean nothing to a local model; it takes {EXTRA_FIELDS} only.")
    effort = extra.get(EFFORT_FIELD)
    # The release's template also takes the effort as a number, which Halo's row reader refuses: it reads level names.
    numeric_effort = isinstance(effort, (int, float)) and not isinstance(effort, bool)
    if numeric_effort and not 0 <= effort <= MAX_NUMERIC_EFFORT:
        raise ValueError(f"a numeric reasoning effort is between 0 and {MAX_NUMERIC_EFFORT}, not {effort}")
    loaded, tokenizer = load_local_model(model, adapter)
    tokens = _turn_tokens(tokenizer)
    opening = direct_answer_opening(tokenizer, effort)
    device = torch.device("cuda", torch.cuda.current_device())
    sampling = {"max_new_tokens": max_tokens, "eos_token_id": tokens.end_turn, "pad_token_id": tokens.pad}
    # Sampling keeps the release's generation_config top_p/top_k, as vLLM's default --generation-config auto does.
    greedy = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None}
    sampling |= {"do_sample": True, "temperature": temperature} if temperature > 0 else greedy
    lock = threading.Lock()

    def respond(item: dict, seed: int) -> dict:
        row = {TOOLS_FIELD: item.get("tools"), EFFORT_FIELD: None if numeric_effort else effort}
        template_kwargs = chat_template_kwargs(row, False, TOOLS_FIELD, EFFORT_FIELD)
        if numeric_effort:
            template_kwargs[EFFORT_FIELD] = effort
        with lock:
            started = time.monotonic()
            text = render_generation_prompt(tokenizer, item["messages"], **template_kwargs)
            prompt = tokenize_rendered(tokenizer, text, for_generation=True)["input_ids"] + opening
            input_ids = torch.tensor([prompt], device=device)
            torch.manual_seed(_sampling_seed(item["item_id"], seed))
            try:
                output = loaded.generate(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=True, **sampling
                )
            except torch.OutOfMemoryError as e:
                torch.cuda.empty_cache()
                error = f"CUDA out of memory generating after a {len(prompt)}-token prompt: {e}"
                return {"response": None, "reasoning": None, "error": error}
            completion = output[0, len(prompt) :].tolist()
            stopped = bool(completion) and completion[-1] == tokens.end_turn
            turn = opening + (completion[:-1] if stopped else completion)
            usage = {
                "finish_reason": "stop" if stopped else "length",
                "prompt_tokens": len(prompt) - len(opening),
                "completion_tokens": len(completion),
                "seconds": time.monotonic() - started,
                # read off the tokens themselves, so a turn that cannot be parsed or was cut off keeps them
                "first_token": tokenizer.convert_ids_to_tokens(completion[0]) if completion else None,
                "first_kind": next((tokens.kinds[token] for token in turn if token in tokens.kinds), "unknown"),
            }
            try:
                read = read_turn(tokenizer, turn, complete=stopped)
            except ValueError as e:  # the model's own output, so a failed answer and no failed request
                return {"response": None, "reasoning": None, "error": None, "malformed": str(e), **usage}
        return {**read, "error": None, **usage}

    return respond
