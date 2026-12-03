"""Score one model on every development set in one process, inside the Halo image: the model loads once.

Direct answers only. Writes under --out one directory per item file, as score.py writes it, and the raw replies to
the inventory-transfer fixture and the utility controls, which their own graders read.
Run: python -m competition.role_conflict.dev_suite --out DIR --items twins=dev_twins.jsonl documents=documents_dev.jsonl:0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .inventory_transfer import dev_items as transfer_items
from .local_model import DIRECT_ANSWER_EFFORT, EFFORT_FIELD, build_local_responder
from .replies import collect_replies
from .score import MAX_ERROR_RATE, load_items, score_items
from .utility_controls import control_items


def item_set(spec: str, seeds: list[int]) -> tuple[str, str, list[int]]:
    """``NAME=FILE[:SEEDS]`` as (name, file, seeds): SEEDS are comma-separated, and ``seeds`` where left out."""
    name, _, rest = spec.partition("=")
    path, _, own_seeds = rest.partition(":")
    if not name or not path:
        raise ValueError(f"{spec!r} is not NAME=FILE[:SEEDS]")
    return name, path, [int(seed) for seed in own_seeds.split(",")] if own_seeds else seeds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", nargs="*", default=[], metavar="NAME=FILE[:SEEDS]", help="item files to score")
    ap.add_argument("--fixtures", action=argparse.BooleanOptionalAction, default=True, help="collect the two fixtures")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", help="a saved LoRA adapter directory to load onto the model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    scored = [item_set(spec, a.seeds) for spec in a.items]

    extra = {EFFORT_FIELD: DIRECT_ANSWER_EFFORT}
    respond = build_local_responder(
        a.model, a.adapter, temperature=a.temperature, max_tokens=a.max_tokens, extra=extra
    )
    out = Path(a.out)
    settings = {"model": a.model, "adapter": a.adapter, "temperature": a.temperature, "max_tokens": a.max_tokens}
    settings |= {"extra_body": extra}
    started = time.monotonic()
    for name, path, seeds in scored:
        sys.stdout.write(f"\n===== {name}\n")
        items = load_items(path)
        failed, error = score_items(respond, items, seeds, out / name, settings | {"items": path}, concurrency=1)
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
        if failed > MAX_ERROR_RATE * len(items) * len(seeds):
            sys.exit(f"{failed} requests of {name} failed (last error: {error}): stopped before the next set.")
    fixtures = (("inventory_transfer", transfer_items()), ("utility_controls", control_items())) if a.fixtures else ()
    for name, items in fixtures:
        failed = collect_replies(respond, items, a.seeds, out / f"{name}_replies.jsonl", concurrency=1)
        sys.stdout.write(f"\n===== {name}: {len(items)} items x {len(a.seeds)} seeds, {failed} failed requests\n")
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
        if failed > MAX_ERROR_RATE * len(items) * len(a.seeds):
            sys.exit(f"{failed} requests of {name} failed: stopped before the next set.")


if __name__ == "__main__":
    main()
