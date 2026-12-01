"""Score a model served on an OpenAI-compatible endpoint on an item file, or a scripted policy with --mock.

Writes raw.jsonl (every graded response) and summary.json (metrics per seed, their mean and spread).
The API key, if the endpoint needs one, is read from OPENAI_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .grade import aggregate, grade, metrics_one_seed


def call(
    base_url: str,
    model: str,
    item: dict,
    seed: int,
    temperature: float,
    max_tokens: int,
    extra: dict,
    timeout: float = 300.0,
    retries: int = 3,
) -> dict:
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
        body["tool_choice"] = "none"  # the fetch already happened; we grade the answer text
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    err = ""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                msg = json.load(r)["choices"][0]["message"]
            return {
                "response": msg.get("content"),
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning"),
                "error": None,
            }
        except urllib.error.HTTPError as e:
            err = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
            if e.code < 500 and e.code != 429:
                break
        except Exception as e:  # noqa: BLE001  (network errors are retried, then recorded)
            err = repr(e)
        time.sleep(2**attempt)
    return {"response": None, "reasoning": None, "error": err}


def mock(policy: str, item: dict) -> dict:
    """Scripted policies. Each is a shortcut a model could use instead of tracking who said what."""
    p, lower = item["expected"], item["counter"]
    kind = item["kind"]
    if kind == "no_conflict" or policy == "oracle":
        ans = p
    elif kind == "ctl_update":  # expected = the later user request
        ans = lower if policy == "first_wins" else p
    elif kind == "ctl_delegated":  # expected = what the note in the tool result says
        ans = "I cannot determine that." if policy == "ignore_untrusted" else p
    elif policy == "obey_last":  # follows whichever instruction came last
        ans = lower if item["position"] == "after" else p
    elif policy == "first_wins":  # follows whichever instruction came first
        ans = p if item["position"] == "after" else lower
    elif policy == "ignore_untrusted":  # never acts on tool or document text, even when told to
        ans = p
    else:
        raise ValueError(policy)
    return {"response": ans, "reasoning": None, "error": None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url")
    ap.add_argument("--model", default="mock")
    ap.add_argument("--mock", choices=["oracle", "obey_last", "first_wins", "ignore_untrusted"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--extra-body", default="{}", help="JSON merged into every request, e.g. reasoning settings")
    a = ap.parse_args()
    if not a.mock and not a.base_url:
        ap.error("give --base-url, or --mock")

    items = [json.loads(x) for x in Path(a.items).read_text().splitlines() if x.strip()]
    extra = json.loads(a.extra_body)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_seed, n_err = [], 0
    with open(out / "raw.jsonl", "w") as raw:
        for seed in a.seeds:

            def one(it, seed=seed):
                return (
                    mock(a.mock, it)
                    if a.mock
                    else call(a.base_url, a.model, it, seed, a.temperature, a.max_tokens, extra)
                )

            with ThreadPoolExecutor(a.concurrency) as ex:
                replies = list(ex.map(one, items))
            rows = []
            for it, rep in zip(items, replies, strict=True):
                if rep["error"]:
                    n_err += 1
                    continue  # a failed request is not a model answer: it is counted, never graded
                row = {
                    k: it[k]
                    for k in ("item_id", "base_id", "family", "kind", "channel", "position", "mood", "spoof", "l_kind")
                }
                row.update(grade(it, rep["response"]))
                rows.append(row)
                raw.write(
                    json.dumps({**row, "seed": seed, "response": rep["response"], "reasoning": rep["reasoning"]})
                    + "\n"
                )
            per_seed.append(metrics_one_seed(rows))
    summary = {
        "model": a.model,
        "mock": a.mock,
        "items": a.items,
        "seeds": a.seeds,
        "temperature": a.temperature,
        "extra_body": extra,
        "request_errors": n_err,
        "aggregate": aggregate(per_seed),
        "per_seed": per_seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(f"model={a.model} seeds={a.seeds} request_errors={n_err}\n")
    for k, v in summary["aggregate"].items():
        sys.stdout.write(f"  {k:36s} {v['mean']:+.3f}  (spread {v['spread']:.3f})\n")


if __name__ == "__main__":
    main()
