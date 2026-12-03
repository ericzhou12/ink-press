"""One responder over several item sets: graded sets as score.py writes them, then raw replies to the two fixtures
and to any other set a grader of its own reads."""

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
    settings: dict, ungraded: list[tuple[str, list[dict], list[int]]] = (),
) -> None:  # fmt: skip
    """Answer and grade each (name, items, seeds) of ``scored`` under ``out``/name, as score.py writes it, then with
    ``fixtures`` collect the raw replies to the transfer fixture and the utility controls at ``seeds``, and those to
    each set of ``ungraded`` at its own seeds, as ``out``/name_replies.jsonl. Exits when more than MAX_ERROR_RATE of
    one set's requests fail, before the next set."""
    started = time.monotonic()
    for name, items, own_seeds in scored:
        sys.stdout.write(f"\n===== {name}\n")
        failed, error = score_items(respond, items, own_seeds, out / name, settings | {"items": name}, concurrency=1)
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
        if failed > MAX_ERROR_RATE * len(items) * len(own_seeds):
            sys.exit(f"{failed} requests of {name} failed (last error: {error}): stopped before the next set.")
    both = (("inventory_transfer", transfer_items(), seeds), ("utility_controls", control_items(), seeds))
    for name, items, own_seeds in [*(both if fixtures else ()), *ungraded]:
        failed = collect_replies(respond, items, own_seeds, out / f"{name}_replies.jsonl", concurrency=1)
        sys.stdout.write(f"\n===== {name}: {len(items)} items x {len(own_seeds)} seeds, {failed} failed requests\n")
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
        if failed > MAX_ERROR_RATE * len(items) * len(own_seeds):
            sys.exit(f"{failed} requests of {name} failed: stopped before the next set.")
