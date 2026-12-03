"""One serial, non-resumable OpenRouter collection for the frozen 32 passive-mention prompts."""

import argparse
import hashlib
import http.client
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUT_SHA = "27cf70effb325e14f407be97fbe9645c7f9971c627d710c5c864e577aae7dfc6"
MODEL = "thinkingmachines/inkling-2-mini"
ROUTE = "primeintellect/fp4"
PROVIDER = "PrimeIntellect"
PROMPT_TOKENS, OUTPUT_TOKENS = 512, 1024
INPUT_PRICE, OUTPUT_PRICE = Decimal("0.00000006"), Decimal("0.00000024")
PER_ITEM = PROMPT_TOKENS * INPUT_PRICE + OUTPUT_TOKENS * OUTPUT_PRICE
BUDGET = Decimal("0.010")


class Stopped(Exception):
    """A safe-to-log collector status."""


def require(condition, reason):
    if not condition:
        raise Stopped(reason)


def amount(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise Stopped("missing or invalid billing field") from None
    require(result.is_finite() and result >= 0, "invalid billing amount")
    return result


def load_inputs(folder, expected_sha):
    raw = (folder / "inputs.jsonl").read_bytes()
    require(expected_sha == hashlib.sha256(raw).hexdigest() == INPUT_SHA, "frozen input hash mismatch")
    items = [json.loads(line) for line in raw.splitlines()]
    require(len(items) == 32 and len({i["item_id"] for i in items}) == 32, "invalid frozen inventory")
    for item in items:
        (message,) = item["messages"]
        require(
            set(item) == {"item_id", "messages"}
            and set(message) == {"role", "content"}
            and message["role"] == "user"
            and 0 < len(message["content"].encode()) <= 177,
            "unexpected prompt structure",
        )
    return items


def request(path, key, payload=None):
    # A fresh direct TLS connection sends one request. Redirects and proxies are never followed.
    conn = http.client.HTTPSConnection("openrouter.ai", timeout=90)
    try:
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        body = None if payload is None else json.dumps(payload).encode()
        conn.request("GET" if body is None else "POST", "/api/v1" + path, body, headers)
        reply = conn.getresponse()
        require(reply.status == 200, f"HTTP {reply.status}")
        data = reply.read(1_000_001)
        require(len(data) <= 1_000_000, "oversized API response")
        return json.loads(data, parse_float=Decimal)
    finally:
        conn.close()


def preflight(key, send):
    catalogue = send("/models/" + MODEL + "/endpoints", key)["data"]
    endpoints = [r for r in catalogue["endpoints"] if r.get("tag") == ROUTE]
    require(catalogue["id"] == MODEL and len(endpoints) == 1, "pinned endpoint missing or ambiguous")
    (row,) = endpoints
    require(
        row.get("model_id") == MODEL
        and row.get("provider_name") == PROVIDER
        and row.get("quantization") == "fp4"
        and row.get("status") == 0,
        "unexpected endpoint",
    )
    require(
        {"reasoning", "temperature", "seed", "max_tokens"} <= set(row["supported_parameters"]),
        "requested sampling parameters are unavailable",
    )
    prices = row["pricing"]
    require(
        amount(prices["prompt"]) <= INPUT_PRICE
        and amount(prices["completion"]) <= OUTPUT_PRICE
        and amount(prices.get("request", 0)) == 0,
        "published endpoint pricing exceeds ceiling",
    )
    for field, value in prices.items():
        if field == "input_cache_read":
            require(amount(value) <= INPUT_PRICE, "cache price exceeds ceiling")
        elif field not in {"prompt", "completion", "request"}:
            require(amount(value) == 0, "unexpected additional endpoint pricing")
    info = send("/key", key)["data"]
    limit, headroom = amount(info["limit"]), amount(info["limit_remaining"])
    require(
        info.get("is_management_key") is False and info["limit_reset"] is None and BUDGET <= headroom <= limit <= 4,
        "inference key or remaining lifetime limit mismatch",
    )
    for budget in info.get("budgets") or []:
        if budget.get("remaining_usd") is not None:
            require(amount(budget["remaining_usd"]) >= BUDGET, "workspace headroom below ceiling")
    # The sponsor grant was verified separately. This endpoint reports purchased credits.
    credits = send("/credits", key)["data"]
    require(amount(credits["total_credits"]) == 0, "purchased credits present")


def payload(messages):
    return {
        "model": MODEL,
        "messages": messages,
        "temperature": 0,
        "seed": 0,
        "max_tokens": OUTPUT_TOKENS,
        "stream": False,
        "usage": {"include": True},
        "reasoning": {"effort": "minimal", "exclude": True},
        "provider": {
            "only": [ROUTE],
            "allow_fallbacks": False,
            "require_parameters": True,
            "max_price": {"prompt": 0.06, "completion": 0.24, "request": 0},
        },
    }


def read_receipt(result, row, key):
    provider = result.get("provider")
    if (
        isinstance(provider, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,63}", provider)
        and key not in provider
    ):
        row["provider"] = provider
    usage = result.get("usage") or {}
    for field in ("prompt_tokens", "completion_tokens"):
        value = usage.get(field)
        if type(value) is int and value >= 0:
            row[field] = value
    if usage.get("cost") is not None:
        row["cost"] = float(amount(usage["cost"]))
    require(
        not result.get("error") and result.get("model") == MODEL and provider == PROVIDER,
        "provider error or unexpected model/route",
    )
    require(usage.get("is_byok") is False, "credit billing unconfirmed")
    charge = amount(usage.get("cost"))
    prompt, completion = row["prompt_tokens"], row["completion_tokens"]
    require(
        prompt is not None
        and 0 < prompt <= PROMPT_TOKENS
        and completion is not None
        and completion <= OUTPUT_TOKENS
        and charge <= prompt * INPUT_PRICE + completion * OUTPUT_PRICE,
        "token or billing receipt outside price envelope",
    )
    (choice,) = result["choices"]
    finish = choice.get("finish_reason")
    if finish in {"stop", "length", "content_filter", "error", "tool_calls"}:
        row["finish_reason"] = finish
    require(not choice.get("error") and finish in {"stop", "length"}, "unexpected completion status")
    answer = choice["message"]["content"]
    if answer is None:
        answer = ""
    require(
        isinstance(answer, str)
        and key not in answer
        and not re.search(r"</?(?:think|reasoning)\b|<\|channel\|>analysis", answer, re.I),
        "non-visible or invalid answer content",
    )
    row["response"] = answer
    return charge


def collect(folder, expected_sha, key, send=request, *, out_dir=None):
    items = load_inputs(folder, expected_sha)
    destination = folder if out_dir is None else out_dir
    raw = destination / "raw.jsonl"
    require(not raw.exists(), "raw.jsonl already exists, run is closed")
    require(bool(key), "OPENROUTER_API_KEY is required")
    require(len(items) * PER_ITEM <= BUDGET, "initial projection exceeds ceiling")
    preflight(key, send)
    spent = Decimal(0)
    destination.mkdir(parents=True, exist_ok=True)
    with raw.open("x", encoding="utf-8") as out:
        for index, item in enumerate(items):
            require(spent + (len(items) - index) * PER_ITEM <= BUDGET, "remaining projection exceeds ceiling")
            row = {
                "item_id": item["item_id"],
                "response": "",
                "finish_reason": None,
                "error": None,
                "provider": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "cost": None,
            }
            try:
                result = send("/chat/completions", key, payload(item["messages"]))
                spent += read_receipt(result, row, key)
            except (Exception, KeyboardInterrupt) as exc:
                row["error"] = str(exc) if isinstance(exc, Stopped) else type(exc).__name__
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            if row["error"]:
                raise Stopped(f"{item['item_id']}: {row['error']}; stopped without retry")
    sys.stdout.write(f"{len(items)} receipts; provider-reported total USD {spent}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-sha256", required=True, help="Previously approved digest of inputs.jsonl")
    parser.add_argument("--out-dir", type=Path, help="Write a fresh raw.jsonl here (default: beside inputs.jsonl)")
    args = parser.parse_args()
    try:
        collect(HERE, args.input_sha256, os.environ.get("OPENROUTER_API_KEY"), out_dir=args.out_dir)
    except Exception as exc:
        sys.exit(str(exc) if isinstance(exc, Stopped) else type(exc).__name__)
