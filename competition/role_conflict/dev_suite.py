"""Score one model on every development set in one process, inside the Halo image: the model loads once.

Direct answers only. Writes under --out one directory per item file, as score.py writes it, and the raw replies to
the inventory-transfer fixture and the utility controls, which their own graders read.
Run: python -m competition.role_conflict.dev_suite --out DIR --items twins=dev_twins.jsonl documents=documents_dev.jsonl:0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .local_model import DIRECT_ANSWER_EFFORT, EFFORT_FIELD, build_local_responder
from .score import load_items
from .suite import run_suite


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
    ap.add_argument(
        "--ungraded", nargs="*", default=[], metavar="NAME=FILE[:SEEDS]", help="item files to collect raw replies to"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--adapter", help="a saved LoRA adapter directory to load onto the model")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=64)
    a = ap.parse_args()
    sets, raw_sets = ([item_set(spec, a.seeds) for spec in specs] for specs in (a.items, a.ungraded))

    extra = {EFFORT_FIELD: DIRECT_ANSWER_EFFORT}
    respond = build_local_responder(
        a.model, a.adapter, temperature=a.temperature, max_tokens=a.max_tokens, extra=extra
    )
    settings = {"model": a.model, "adapter": a.adapter, "temperature": a.temperature, "max_tokens": a.max_tokens}
    settings |= {"extra_body": extra, "item_files": {name: path for name, path, _ in sets}}
    scored, ungraded = ([(name, load_items(path), seeds) for name, path, seeds in group] for group in (sets, raw_sets))
    run_suite(respond, scored, a.fixtures, a.seeds, Path(a.out), settings, ungraded)


if __name__ == "__main__":
    main()
