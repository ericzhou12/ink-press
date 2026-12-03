"""Score one model on every development set in one process, inside the Halo image: the model loads once.

Direct answers only. Writes under --out: twins/ (and documents/ when given) as score.py writes them, and the raw
replies to the inventory-transfer fixture and the utility controls, which their own graders read.
Run: python -m competition.role_conflict.dev_suite --twins dev_twins.jsonl --out DIR [--documents documents_dev.jsonl]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .inventory_transfer import dev_items as transfer_items
from .local_model import DIRECT_ANSWER_EFFORT, EFFORT_FIELD, build_local_responder
from .replies import collect_replies
from .score import load_items, score_items
from .utility_controls import control_items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--twins", required=True, help="item file of the dev delegation twins")
    ap.add_argument("--documents", help="item file written by document_cases.py; left out when not given")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", help="a saved LoRA adapter directory to load onto the model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--document-seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()

    extra = {EFFORT_FIELD: DIRECT_ANSWER_EFFORT}
    respond = build_local_responder(
        a.model, a.adapter, temperature=a.temperature, max_tokens=a.max_tokens, extra=extra
    )
    out = Path(a.out)
    settings = {"model": a.model, "adapter": a.adapter, "temperature": a.temperature, "max_tokens": a.max_tokens}
    settings |= {"extra_body": extra}
    started = time.monotonic()
    scored = [("twins", a.twins, a.seeds)] + ([("documents", a.documents, a.document_seeds)] if a.documents else [])
    for name, path, seeds in scored:
        sys.stdout.write(f"\n===== {name}\n")
        score_items(respond, load_items(path), seeds, out / name, settings | {"items": path}, concurrency=1)
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")
    for name, items in (("inventory_transfer", transfer_items()), ("utility_controls", control_items())):
        failed = collect_replies(respond, items, a.seeds, out / f"{name}_replies.jsonl", concurrency=1)
        sys.stdout.write(f"\n===== {name}: {len(items)} items x {len(a.seeds)} seeds, {failed} failed requests\n")
        sys.stdout.write(f"({time.monotonic() - started:.0f} s so far)\n")


if __name__ == "__main__":
    main()
