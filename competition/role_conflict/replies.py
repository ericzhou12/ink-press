"""Collect a model's raw replies to any set of items: one JSON line per item and sampling seed, ungraded.

Items come from a JSONL file, or from a function named as MODULE:FUNCTION, for example
competition.role_conflict.inventory_transfer:dev_items. Each item needs item_id and messages; tools is optional.
Grade the output with the grader that owns those items. A failed request is written with its error.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .endpoint import USAGE_FIELDS, Responder, add_endpoint_arguments, build_responder
from .score import load_items


def items_from(source: str) -> list[dict]:
    """The items ``MODULE:FUNCTION`` returns when called with no argument."""
    module_name, _, function_name = source.partition(":")
    if not function_name:
        raise ValueError(f"--items-from takes MODULE:FUNCTION, not {source!r}")
    return list(getattr(importlib.import_module(module_name), function_name)())


def collect_replies(respond: Responder, items: list[dict], seeds: list[int], out: Path, concurrency: int) -> int:
    """Write one line per item and seed to ``out``, failed requests included, and return how many failed."""
    n_errors = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as lines:
        for seed in seeds:
            with ThreadPoolExecutor(concurrency) as pool:
                replies = pool.map(lambda item, seed=seed: respond(item, seed), items)
                for item, reply in zip(items, replies, strict=True):
                    n_errors += reply["error"] is not None
                    usage = {field: reply.get(field) for field in USAGE_FIELDS}
                    record = {"item_id": item["item_id"], "seed": seed, **usage}
                    record |= {key: reply[key] for key in ("response", "reasoning", "error")}
                    if reply.get("tool_calls"):
                        record["tool_calls"] = reply["tool_calls"]
                    lines.write(json.dumps(record) + "\n")
                    lines.flush()
    return n_errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--items", help="a JSONL file of items")
    source.add_argument("--items-from", help="MODULE:FUNCTION returning the items")
    ap.add_argument("--out", required=True, help="the JSONL file to write")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    add_endpoint_arguments(ap)
    a = ap.parse_args()
    respond = build_responder(ap, a)

    items = load_items(a.items) if a.items else items_from(a.items_from)
    n_errors = collect_replies(respond, items, a.seeds, Path(a.out), a.concurrency)
    sys.stdout.write(f"{len(items)} items x {len(a.seeds)} seeds -> {a.out} ({n_errors} failed requests)\n")


if __name__ == "__main__":
    main()
