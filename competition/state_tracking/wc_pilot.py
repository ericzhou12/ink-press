"""Collect one registered panel on promotional credits. No live command by default."""

import os
import signal
import time
from datetime import UTC, datetime
from pathlib import Path

from competition.role_conflict.application_reading.whitecircle.run_calibration import request, save

from . import wc_correction, wc_inventory, wc_reward_stress, wc_state_evidence

N = 1024
HOST = "us.whitecircle.com"
SECONDS = 90 * 60
GAP = 0.30


def usage(key):
    day = datetime.now(UTC).date().isoformat()
    data = request(HOST, key, f"/api/usage?from=2026-12-01&to={day}")
    messages = data["message"]
    n = messages["count"]
    costs = [data["total_micros"], messages["cost_micros"]]
    if type(n) is not int or n < 0 or any(type(v) is not int or v != 0 for v in costs):
        raise ValueError("Expected promotional usage only")
    return n


def panel(name):
    if name == "revision":
        study = wc_reward_stress
    elif name == "inventory":
        study = wc_inventory
    elif name == "state-evidence":
        study = wc_state_evidence
    else:
        raise ValueError("Unknown pilot")
    rows = study.cases()
    if len(rows) != study.N or study.digest(rows) != study.FROZEN:
        raise ValueError("Unregistered fixtures or policy")
    return rows, study.FROZEN


def collect(name, directory, key, environment, *, before):
    """Call only after verifying promo balance, pricing, payer, timing and no concurrent use."""
    rows, frozen = panel(name)
    directory = Path(directory)
    if not key or not environment or directory.stat().st_mode & 0o077:
        raise ValueError("Missing credentials or nonprivate directory")
    # The evidence panel follows the inventory pilot. Earlier options start at the original baseline.
    allowed = (231 + N,) if name == "state-evidence" else (231, 231 + N)
    if before not in allowed:
        raise ValueError("Unexpected baseline")
    end = time.monotonic() + SECONDS
    next_start = 0.0
    events = 0

    def expire(*_):
        raise TimeoutError("Pilot deadline")

    def check_time():
        if time.monotonic() >= end:
            expire()

    def post(body):
        nonlocal next_start, events
        if events >= 2 * len(rows) or len(body["events"]) != 1 or body.get("skip", False) is not (events % 2 == 0):
            raise ValueError("Unexpected event count or billing mode")
        time.sleep(max(0, next_start - time.monotonic()))
        check_time()
        next_start = time.monotonic() + GAP
        events += 1
        result = request(HOST, key, "/api/events", body)
        check_time()
        return result

    old = signal.signal(signal.SIGALRM, expire)
    signal.alarm(SECONDS)
    try:
        if usage(key) != before:
            raise ValueError("Workspace usage changed")
        path = directory / f"wc-{name}-{frozen[:12]}.jsonl"
        with path.open("x", encoding="utf-8") as journal:
            os.fchmod(journal.fileno(), 0o600)
            save(journal, {"sha256": frozen})
            for i, trial in enumerate(rows):
                if i and i % 64 == 0:
                    count = usage(key)
                    if not before <= count <= before + i:
                        raise ValueError("Unexpected concurrent use")
                check_time()
                save(journal, {"started": i})
                flag = wc_correction.check(post, trial, environment, trial.get("policy", wc_correction.POLICY))
                save(journal, {"index": i, "flagged": flag})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    return path
