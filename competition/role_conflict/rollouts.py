"""Sample several completions per training prompt from an endpoint (or a scripted policy with --mock).

Writes one JSON line per item: the item plus its samples. A rerun with the same --out skips the items already
there, so an interrupted collection resumes.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .endpoint import add_endpoint_arguments, build_responder, require_live
from .score import load_items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=8, help="completions per prompt: one group of the dataset")
    add_endpoint_arguments(ap)
    ap.set_defaults(temperature=1.0)
    a = ap.parse_args()
    respond = build_responder(ap, a)

    out = Path(a.out)
    done = {json.loads(line)["item_id"] for line in out.read_text().splitlines()} if out.exists() else set()
    items = [item for item in load_items(a.items) if item["item_id"] not in done]
    n_errors, n_written = 0, 0
    if items:
        require_live(respond, items[0])

    def sample(item: dict) -> list[dict]:
        return [respond(item, seed) for seed in range(a.samples)]

    with open(out, "a") as f, ThreadPoolExecutor(a.concurrency) as pool:
        for item, replies in zip(items, pool.map(sample, items), strict=True):
            n_errors += sum(reply["error"] is not None for reply in replies)
            samples = [
                {"response": reply["response"], "reasoning": reply["reasoning"]}
                for reply in replies
                if reply["error"] is None
            ]
            f.write(json.dumps({**item, "samples": samples, "sampling_temperature": a.temperature}) + "\n")
            f.flush()
            n_written += 1
    sys.stdout.write(
        f"{n_written} items sampled ({len(done)} already in {a.out}), {a.samples} per item, "
        f"{n_errors} failed requests\n"
    )


if __name__ == "__main__":
    main()
