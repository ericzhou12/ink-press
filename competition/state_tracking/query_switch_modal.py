"""Collect the six query-switching shards once each on bounded Modal workers."""

import subprocess
import sys
import time
from pathlib import Path

from . import panel_worker as worker
from .panel_modal import configure

app, volume, register = configure(worker.QUERY_SWITCH[0], "query_switch")


@register
def collect(revision: str, index: int) -> None:
    started = time.monotonic()
    if index not in range(len(worker.QUERY_SWITCH)):
        raise ValueError("Unexpected query-switching shard")
    part = worker.QUERY_SWITCH[index]
    volume.reload()
    data = (Path("/workspace") / part.filename).read_bytes()
    worker.measure(part, revision, data, started, commit=volume.commit)


@app.local_entrypoint()
def launch(revision: str):
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != revision or subprocess.check_output(
        ["git", "status", "--porcelain"]
    ):
        raise ValueError("Launch requires the clean registered revision")
    calls = []
    for index in range(len(worker.QUERY_SWITCH)):
        call = collect.spawn(revision, index)
        calls.append(call)
        sys.stdout.write(f"Started {index} {call.object_id}\n")
        sys.stdout.flush()
    failed = []
    for index, call in enumerate(calls):
        try:
            call.get()
            sys.stdout.write(f"Completed {index}\n")
            sys.stdout.flush()
        except Exception as exc:
            failed.append((index, type(exc).__name__))
    if failed:
        raise RuntimeError(f"Review incomplete collections: {failed}")
