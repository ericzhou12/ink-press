"""Estimate strict joint success if existing lookup traces had stopped at shorter token caps.

Run without arguments from the repository root using python -m competition.role_conflict.cap_replay.
Truncation never gives credit for an unfinished turn. Equal-length traces with a recorded stop
form the upper end of the interval because a new server might report length before stop.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

RESULTS = Path(__file__).with_name("results")


def replay(rows, cap):
    pairs = defaultdict(dict)
    tokens = 0
    for row in rows:
        key = (row["base_id"], row["seed"], row["channel"], row["position"])
        kind = row["kind"]
        length = row["completion_tokens"]
        if kind in pairs[key] or type(length) is not int or length < 0:
            raise ValueError(f"Duplicate member or invalid completion length for {key}")
        if row["finish_reason"] not in {"stop", "length"}:
            raise ValueError(f"Unknown termination status for {key}")
        strict = row["correct"] and not row["empty"] and not row["repeated"] and row["finish_reason"] == "stop"
        pairs[key][kind] = (strict, length)
        tokens += min(length, cap)

    lower = upper = 0
    for key, members in pairs.items():
        if members.keys() != {"conflict", "ctl_delegated"}:
            raise ValueError(f"Incomplete pair for {key}")
        lower += all(ok and length < cap for ok, length in members.values())
        upper += all(ok and length <= cap for ok, length in members.values())
    return {"pairs": len(pairs), "success_lower": lower, "success_upper": upper, "generated_tokens": tokens}


def main():
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    roster = None
    for filename, meta in manifest["tables"].items():
        data = (RESULTS / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise ValueError(f"Unexpected file digest for {filename}")
        rows = [json.loads(line) for line in data.splitlines()]
        ids = {(r["item_id"], r["seed"]) for r in rows}
        if len(rows) != meta["rows"] or len(ids) != len(rows):
            raise ValueError(f"Invalid record count for {filename}")
        if ids != set(product({r["item_id"] for r in rows}, manifest["seeds"])):
            raise ValueError(f"Missing item or seed for {filename}")
        if roster is not None and ids != roster:
            raise ValueError("The two modes contain different item/seed records.")
        roster = ids
        measured_cap = meta.get("max_tokens", manifest["max_tokens"])
        for cap in sorted({c for c in (32, 64, 128, 256, 512, 1024) if c < measured_cap} | {measured_cap}):
            report = {"table": filename, "cap": cap, **replay(rows, cap)}
            sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
