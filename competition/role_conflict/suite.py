"""One responder over several item sets: graded sets as score.py writes them, then the raw replies to the two fixtures."""

from __future__ import annotations

import sys
import time
from pathlib import Path

from .endpoint import Responder
from .inventory_transfer import dev_items as transfer_items
from .replies import collect_replies
from .score import MAX_ERROR_RATE, score_items
from .utility_controls import control_items


def run_suite(
    respond: Responder, scored: list[tuple[str, list[dict], list[int]]], fixtures: bool, seeds: list[int], out: Path,
    settings: dict,
) -> None:  # fmt: skip
    """Answer and grade each (name, items, seeds) of ``scored`` under ``out``/name, as score.py writes it, then with
    ``fixtures`` collect the raw replies to the transfer fixture and the utility controls at ``seeds``. Exits when
    more than MAX_ERROR_RATE of one set's requests fail, before the next set."""
    started = time.monotonic()
    for name, items, own_seeds in scored:
        sys.stdout.write(f"\n===== {name}\n")
        failed, error = score_items(respond, items, own_seeds, out / name, settings | {"items": name}, concurrency=1)
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
        if failed > MAX_ERROR_RATE * len(items) * len(own_seeds):
            sys.exit(f"{failed} requests of {name} failed (last error: {error}): stopped before the next set.")
    collected = (("inventory_transfer", transfer_items()), ("utility_controls", control_items())) if fixtures else ()
    for name, items in collected:
        failed = collect_replies(respond, items, seeds, out / f"{name}_replies.jsonl", concurrency=1)
        sys.stdout.write(f"\n===== {name}: {len(items)} items x {len(seeds)} seeds, {failed} failed requests\n")
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
        if failed > MAX_ERROR_RATE * len(items) * len(seeds):
            sys.exit(f"{failed} requests of {name} failed: stopped before the next set.")
