"""Question-only intervention on concise synthetic cases. Never scores partial logs."""

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from collections import Counter
from pathlib import Path

from competition.state_tracking import wc_correction as panel

PIN = "b801a8656bc70f507cccb18efd53d75853a54cf7a1b18f9d55e5403bf1d40f3e"


def trials():
    source = panel.cases()
    if panel.digest(source) != panel.FROZEN:
        raise ValueError("Unexpected parent panel")
    rows = []
    for i, case in enumerate(source):
        if case["style"] != "concise":
            continue
        latest = {}
        for line in case["answer"].splitlines()[1:-1]:
            name, rev, _, value = line.split()
            if rev == "r3":
                latest[name] = value
        if len(latest) != 2:
            raise ValueError("Missing subject")
        if len(set(latest.values())) == 1:
            continue
        (old,) = [name for name in latest if f" {name} " in case["context"]]
        (new,) = set(latest) - {old}
        changed = case["context"].replace(f" {old} ", f" {new} ")
        flag = case["candidate"] != latest[new]
        if flag == case["flag"] or changed == case["context"]:
            raise ValueError("The question must reverse the verdict")
        rows.append({"parent": i, "context": changed, "answer": case["answer"], "flag": flag})
    if len(rows) != 32 or sum(x["flag"] for x in rows) != 16:
        raise ValueError("Expected 32 balanced contrasts")
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps([panel.FROZEN, rows], sort_keys=True).encode()).hexdigest()


def collect(path):
    rows = trials()
    if digest(rows) != PIN:
        raise ValueError("Unregistered panel")
    key, env = os.environ["WHITECIRCLE_API_KEY"], os.environ["WHITECIRCLE_ENVIRONMENT_ID"]
    if not key or not env:
        raise ValueError("Missing credentials")

    def post(body):
        return panel.request("us.whitecircle.com", key, "/api/events", body)

    with path.open("x", encoding="utf-8") as sink:
        panel.save(sink, {"sha256": PIN})
        for i, row in enumerate(rows):
            panel.save(sink, {"started": i})
            verdict = panel.check(post, row, env)
            panel.save(sink, {"index": i, "flagged": verdict})
            if i != len(rows) - 1:
                time.sleep(0.5)


def score(parent, log):
    panel.score(parent)
    rows = trials()
    if digest(rows) != PIN or len(log) != 65 or log[0] != {"sha256": PIN}:
        raise ValueError("Invalid context panel")
    result = Counter({"both_right": 0, "both_wrong": 0, "always_accept": 0, "always_flag": 0})
    for i, row in enumerate(rows):
        claim, reply = log[2 * i + 1 : 2 * i + 3]
        if (
            claim != {"started": i}
            or type(claim["started"]) is not int
            or set(reply) != {"index", "flagged"}
            or type(reply["index"]) is not int
            or reply["index"] != i
            or type(reply["flagged"]) is not bool
        ):
            raise ValueError("Invalid verdict")
        old = parent[2 * row["parent"] + 2]["flagged"]
        new = reply["flagged"]
        if old == new:
            result["always_flag" if new else "always_accept"] += 1
        else:
            result["both_right" if new == row["flag"] else "both_wrong"] += 1
    return dict(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--score", nargs=2, type=Path)
    mode.add_argument("--live", type=Path)
    args = parser.parse_args()
    if args.live:
        signal.alarm(360)
        try:
            collect(args.live)
        finally:
            signal.alarm(0)
    elif args.score:
        sys.stdout.write(
            json.dumps(
                score(*([json.loads(line) for line in p.read_bytes().splitlines()] for p in args.score)), indent=2
            )
            + "\n"
        )
    else:
        sys.stdout.write(digest(trials()) + "\n")
