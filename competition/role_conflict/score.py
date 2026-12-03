"""Score a model served on an OpenAI-compatible endpoint on an item file, a scripted policy with --mock, or the
replies of an earlier run with --replay.

Writes raw.jsonl (every graded response) and summary.json (metrics per seed, their mean and spread).
The API key is read from OPENROUTER_API_KEY for openrouter.ai and from OPENAI_API_KEY for any other endpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .endpoint import USAGE_FIELDS, Responder, add_endpoint_arguments, build_responder, require_live
from .grade import aggregate, grade, metrics_one_seed

MAX_ERROR_RATE = 0.02  # the share of an item file's requests that may fail before its run counts as failed
ROW_FIELDS = (
    "item_id", "base_id", "family", "eval_only_family", "kind", "channel", "position", "mood", "spoof", "l_kind", "l_top",
)  # fmt: skip


def load_items(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def with_system_suffix(item: dict, suffix: str) -> dict:
    """``item`` with ``suffix`` added to its system message: a prompt-only baseline to hold a trained model against."""
    system, *rest = item["messages"]
    if system["role"] != "system":
        raise ValueError(f"{item['item_id']} opens on a {system['role']} message, not a system message")
    return {**item, "messages": [{**system, "content": f"{system['content']} {suffix}"}, *rest]}


def score_items(
    respond: Responder, items: list[dict], seeds: list[int], out: Path, settings: dict, concurrency: int
) -> tuple[int, str]:
    """Answer and grade ``items`` at every seed, write raw.jsonl and summary.json under ``out`` and print the
    metrics. ``settings`` is recorded in the summary. Returns how many requests failed and the last error."""
    out.mkdir(parents=True, exist_ok=True)
    per_seed, n_errors, last_error = [], 0, ""
    with open(out / "raw.jsonl", "w") as raw:
        for seed in seeds:
            rows = []
            with ThreadPoolExecutor(concurrency) as pool:
                replies = pool.map(lambda item, seed=seed: respond(item, seed), items)
                for item, reply in zip(items, replies, strict=True):  # in item order, each as soon as it is ready
                    if reply["error"]:  # a failed request is not a model answer: counted, never graded
                        n_errors += 1
                        last_error = reply["error"]
                        continue
                    row = {field: item[field] for field in ROW_FIELDS} | grade(item, reply["response"])
                    row |= {field: reply.get(field) for field in USAGE_FIELDS}
                    rows.append(row)
                    answers = {"expected": item["expected"], "counter": item["counter"], "seed": seed}
                    record = {**row, **answers, "response": reply["response"], "reasoning": reply["reasoning"]}
                    raw.write(json.dumps(record) + "\n")
                    raw.flush()  # a run stopped midway keeps what it had
            per_seed.append(metrics_one_seed(rows, items))
    summary = {**settings, "seeds": seeds, "request_errors": n_errors}
    summary |= {"aggregate": aggregate(per_seed), "per_seed": per_seed}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    sys.stdout.write(f"model={settings.get('model')} seeds={seeds} request_errors={n_errors}\n")
    for name, value in summary["aggregate"].items():
        sys.stdout.write(f"  {name:40s} {value['mean']:+.3f}  (spread {value['spread']:.3f})\n")
    return n_errors, last_error


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--max-error-rate",
        type=float,
        default=MAX_ERROR_RATE,
        help="exit non-zero when more requests than this share fail",
    )
    ap.add_argument("--system-suffix", help="text added to every item's system message, for a prompt-only baseline")
    add_endpoint_arguments(ap)
    a = ap.parse_args()
    respond = build_responder(ap, a)

    items = load_items(a.items)
    if a.system_suffix:
        items = [with_system_suffix(item, a.system_suffix) for item in items]
    out = Path(a.out)
    if a.replay and Path(a.replay).resolve() == (out / "raw.jsonl").resolve():
        ap.error("--out holds the --replay file: writing there would overwrite the run being re-graded")
    if not a.replay:
        require_live(respond, items[0])
    settings = {
        "model": a.model,
        "mock": a.mock,
        "replay": a.replay,
        "system_suffix": a.system_suffix,
        "items": a.items,
        "temperature": a.temperature,
        "max_tokens": a.max_tokens,
        "extra_body": json.loads(a.extra_body),
    }
    n_errors, last_error = score_items(respond, items, a.seeds, out, settings, a.concurrency)
    error_rate = n_errors / (len(items) * len(a.seeds))
    if error_rate > a.max_error_rate:
        sys.exit(f"{error_rate:.1%} of requests failed (last error: {last_error}). The metrics above are incomplete.")


if __name__ == "__main__":
    main()
