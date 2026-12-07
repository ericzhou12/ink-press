"""Audit an archived WEIGHT-EDIT-1 run before scoring.

python -m competition.state_tracking.weight_audit ARCHIVE --revision FULL_COMMIT
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from .readout import load
from .weight_modal import LABEL, ORDER, PROJECT, TIMEOUT, command, manifest
from .weight_readout import compare
from .weight_roster import check, project, roster

FILES = ("inputs.jsonl", "job.json", "adapters.json", "finished.json", *(f"{arm}/replies.jsonl" for arm in ORDER))


def audit(root, revision):
    hashes = json.loads((root / "sha256.json").read_text())
    if set(hashes) != set(FILES) or any(
        hashlib.sha256((root / f).read_bytes()).hexdigest() != hashes[f] for f in FILES
    ):
        raise ValueError("Incomplete or changed evidence")
    items = roster()
    if check(items) != manifest("roster.json") or project(items) != (root / "inputs.jsonl").read_bytes():
        raise ValueError("Mismatched roster")
    record = json.loads((root / "job.json").read_text())
    finished = json.loads((root / "finished.json").read_text())
    elapsed = finished.pop("elapsed_seconds")
    if record != finished or type(elapsed) not in (int, float) or not 0 < elapsed <= TIMEOUT:
        raise ValueError("Incomplete job")
    if not re.fullmatch("[a-f0-9]{40}", revision) or record["revision"] != revision:
        raise ValueError("Wrong source revision")
    if record["hardware"] != "H200" or record["timeout"] != TIMEOUT or record["order"] != list(ORDER):
        raise ValueError("Changed execution settings")
    args = record["commands"]["original"]
    folder = Path(args[args.index("--adapter") + 1]).parent
    expected = {arm: command(PROJECT / "evals" / LABEL, folder, arm) for arm in ORDER}
    if record["commands"] != expected:
        raise ValueError("Changed generation settings")
    reports = json.loads((root / "adapters.json").read_text())
    edits = manifest("edits.json")
    for arm in ORDER:
        for field in ("weights_sha256", "config_sha256", "source_weights_sha256", "arm", "changed_matrices", "scale"):
            if reports[arm][field] != edits[arm][field]:
                raise ValueError(f"Unexpected weights for {arm}")
    arms = {arm: load(root / arm / "replies.jsonl") for arm in ORDER}
    if any([r["item_id"] for r in rows] != [i["item_id"] for i in items] for rows in arms.values()):
        raise ValueError("Unexpected request order")
    return compare(items, arms, seeds=[0]) | {"elapsed_seconds": elapsed, "revision": revision}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.root, args.revision), indent=2, allow_nan=False) + "\n")
