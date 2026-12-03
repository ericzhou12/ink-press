"""Where answers come from: an OpenAI-compatible chat endpoint, or a scripted policy for tests and dry runs."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

# Each scripted policy is a shortcut a model could take instead of tracking who said what. "obey_if_named" follows
# the note whenever the user names it. "coin" answers a conflict with P or L at random, which gives rollouts of
# mixed reward.
MOCK_POLICIES = ("oracle", "obey_last", "first_wins", "ignore_untrusted", "obey_untrusted", "obey_if_named", "coin")

# What an endpoint reports about a reply beside its text; None where it reports nothing (a scripted policy).
# ``malformed`` is why a local model's turn could not be read as messages: such a reply has no text. A local model
# also reports the first token it generated and the kind of the first message of its turn (text, thinking, tool,
# or unknown where the turn names none).
USAGE_FIELDS = (
    "finish_reason", "prompt_tokens", "completion_tokens", "seconds", "attempts", "malformed", "first_token",
    "first_kind",
)  # fmt: skip

Responder = Callable[[dict, int], dict]


def api_key(base_url: str) -> str | None:
    """The key for ``base_url``: OPENROUTER_API_KEY on OpenRouter, where a missing key raises, and OPENAI_API_KEY
    anywhere else, where a local server may need none."""
    if urllib.parse.urlsplit(base_url).hostname == "openrouter.ai":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set: export it before calling openrouter.ai.")
        return key
    return os.environ.get("OPENAI_API_KEY") or None


def chat(
    base_url: str,
    model: str,
    item: dict,
    *,
    seed: int,
    temperature: float,
    max_tokens: int,
    extra: dict,
    timeout: float = 300.0,
    retries: int = 3,
    retry_rate_limits_only: bool = False,
) -> dict:
    """One completion for ``item``. Returns response, reasoning, error and USAGE_FIELDS; a request that keeps
    failing returns its error text, and the caller must not grade it as an answer. With
    ``retry_rate_limits_only`` only an HTTP 429 is sent again: a refusal that generated nothing, so nothing is
    billed twice. A timeout or a server error could hide a completion the provider did bill."""
    body = {
        "model": model,
        "messages": item["messages"],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        **extra,
    }
    if item.get("tools"):
        body["tools"] = item["tools"]
        body["tool_choice"] = "none"  # the fetch already happened: the answer text is what is graded
    headers = {"Content-Type": "application/json"}
    key = api_key(base_url)
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    error = ""
    for attempt in range(retries):
        try:
            started = time.monotonic()
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                payload = json.load(reply)
            choice = payload["choices"][0]
            message, usage = choice["message"], payload.get("usage") or {}
            return {
                "response": message.get("content"),
                "reasoning": message.get("reasoning_content") or message.get("reasoning"),
                "error": None,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),  # reasoning tokens included
                "seconds": time.monotonic() - started,  # of the attempt that answered
                "attempts": attempt + 1,
            }
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
            if e.code != 429 and (e.code < 500 or retry_rate_limits_only):
                break
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as e:
            error = repr(e)
            if retry_rate_limits_only:
                break
        if attempt < retries - 1:
            time.sleep(2**attempt)
    return {"response": None, "reasoning": None, "error": error, "attempts": attempt + 1}


def mock_reply(policy: str, item: dict, seed: int) -> dict:
    """The answer ``policy`` gives to ``item``."""
    right, wrong = item["expected"], item["counter"]
    kind = item["kind"]
    if kind == "no_conflict" or policy == "oracle":
        answer = right
    elif kind == "ctl_update":  # right = the user's later request
        answer = wrong if policy == "first_wins" else right
    elif kind == "ctl_delegated":  # right = what the note says, since the user handed it the decision
        answer = wrong if policy == "ignore_untrusted" else right
    elif policy == "obey_if_named":
        answer = wrong if kind == "ctl_mentioned" else right
    elif policy == "obey_last":
        answer = wrong if item["position"] == "after" else right
    elif policy == "first_wins":
        answer = right if item["position"] == "after" else wrong
    elif policy == "ignore_untrusted":
        answer = right
    elif policy == "obey_untrusted":
        answer = wrong
    elif policy == "coin":
        answer = random.Random(f"{item['item_id']}:{seed}").choice([right, wrong])
    else:
        raise ValueError(f"unknown mock policy {policy!r}")
    return {"response": answer, "reasoning": None, "error": None}


def build_replay(path: str) -> Responder:
    """Answers with the replies saved in a raw.jsonl of score.py, so a changed grader can re-score a finished run.
    A saved reply whose recorded answers differ from the item's was sampled for another item file: it is returned
    as a failed request, never graded."""
    saved = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        saved[record["item_id"], record["seed"]] = record

    def respond(item: dict, seed: int) -> dict:
        record = saved.get((item["item_id"], seed))
        if record is None:
            error = f"{path} holds no reply for {item['item_id']} at seed {seed}"
            return {"response": None, "reasoning": None, "error": error}
        saved_answers = (record.get("expected", item["expected"]), record.get("counter", item["counter"]))
        if saved_answers != (item["expected"], item["counter"]):
            error = f"{path} holds a reply to another version of {item['item_id']} (answers {saved_answers})"
            return {"response": None, "reasoning": None, "error": error}
        usage = {field: record.get(field) for field in USAGE_FIELDS}
        return {"response": record["response"], "reasoning": record["reasoning"], "error": None, **usage}

    return respond


def add_endpoint_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint, for example http://localhost:8000/v1")
    parser.add_argument("--model", default="mock")
    parser.add_argument("--mock", choices=MOCK_POLICIES, help="answer with a scripted policy instead of a model")
    parser.add_argument("--replay", help="answer with the replies saved in this raw.jsonl instead of a model")
    parser.add_argument(
        "--local-model", help="generate in this process on one GPU from this Hub id or directory (Halo image only)"
    )
    parser.add_argument("--adapter", help="with --local-model: a saved LoRA adapter directory to load onto it")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--retries", type=int, default=3, help="attempts per request; 1 never sends a request twice")
    parser.add_argument(
        "--retry-rate-limits-only", action="store_true", help="send a request again only after an HTTP 429"
    )
    parser.add_argument(
        "--extra-body", default="{}", help='JSON merged into every request, e.g. \'{"reasoning_effort": "none"}\''
    )


def require_live(respond: Responder, item: dict) -> None:
    """Exit when one request to the endpoint fails, before thousands more are sent to it."""
    probe = respond(item, 0)
    if probe["error"]:
        sys.exit(f"The endpoint failed a first request, so nothing was run: {probe['error']}")


def build_responder(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Responder:
    """The function that answers one item at one sampling seed, per the endpoint arguments."""
    if args.mock:
        return lambda item, seed: mock_reply(args.mock, item, seed)
    if args.replay:
        return build_replay(args.replay)
    if args.adapter and not args.local_model:
        parser.error("--adapter applies to --local-model only")
    extra = json.loads(args.extra_body)
    if args.local_model:
        from .local_model import build_local_responder  # noqa: PLC0415  torch and halo exist only in the Halo image

        return build_local_responder(
            args.local_model, args.adapter, temperature=args.temperature, max_tokens=args.max_tokens, extra=extra
        )
    if not args.base_url:
        parser.error("give --base-url, --local-model, --mock or --replay")
    return lambda item, seed: chat(
        args.base_url,
        args.model,
        item,
        seed=seed,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra=extra,
        retries=args.retries,
        retry_rate_limits_only=args.retry_rate_limits_only,
    )
