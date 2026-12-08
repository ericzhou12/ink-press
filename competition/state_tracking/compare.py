"""Compare two finished runs of evaluate.py on the item and seed pairs both answered: the second run's mean
credit less the first's. Refuses runs that differ in anything but the adapter and the prompt baseline's sentence,
or with --effort-screen in anything but the reasoning effort. --untrained-first compares an adapter with the
release at the effort selected for it.

Run: python -m competition.state_tracking.compare --first DIR --second DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budgets import paired_credit_difference
from .prompt_baseline import without_draft_instruction
from .readout import load

# What two runs must share to be compared: the model, the roster before any added sentence, and the sampling.
SHARED = ("model", "temperature", "max_tokens", "extra_body", "seeds")


def require_comparable(first: dict, second: dict, effort_screen: bool = False, untrained_first: bool = False) -> None:
    """Raises unless the two reports name the same roster and the same settings in SHARED. With ``effort_screen``
    the reasoning effort may differ and nothing else may: the adapter and the added sentence have to match. With
    ``untrained_first`` the first run is the release at whatever effort was selected for it, so the effort and
    the adapter may both differ, and the first run has to carry no adapter."""
    held = [name for name in SHARED if not ((effort_screen or untrained_first) and name == "extra_body")]
    differing = [name for name in held if first[name] != second[name]]
    # Archived reports predate the revision field. Compare two such reports, never mix one with a pinned run.
    missing = object()
    if first.get("model_revision", missing) != second.get("model_revision", missing):
        differing.append("model_revision")
    if first["generated"]["roster_sha256"] != second["generated"]["roster_sha256"]:
        differing.append("generated.roster_sha256")
    if untrained_first and first["adapter"]:
        differing.append("adapter of the first run, which has to be the release")
    if effort_screen:
        differing += [name for name in ("adapter",) if first[name] != second[name]]
        if first["generated"]["draft_sentence"] != second["generated"]["draft_sentence"]:
            differing.append("generated.draft_sentence")
    if differing:
        raise ValueError(f"the runs differ in {differing}, so their replies are not answers to the same requests")


def roster_of(run: Path) -> list[dict]:
    """The items of ``run`` with the prompt baseline's sentence taken back out of each system message."""
    return without_draft_instruction(load(str(run / "items.jsonl")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--first", required=True, help="the output directory of the run compared against")
    ap.add_argument("--second", required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--effort-screen", action="store_true", help="the runs differ in reasoning effort and in nothing else"
    )
    mode.add_argument(
        "--untrained-first",
        action="store_true",
        help="the first run is the release at its selected effort; the second may add an adapter at another effort",
    )
    a = ap.parse_args()
    first, second = Path(a.first), Path(a.second)
    reports = [json.loads((run / "report.json").read_text()) for run in (first, second)]
    require_comparable(*reports, effort_screen=a.effort_screen, untrained_first=a.untrained_first)
    items = roster_of(first)
    if items != roster_of(second):
        raise ValueError("the two runs wrote different items for one roster checksum")
    paired = paired_credit_difference(
        items, load(str(first / "replies.jsonl")), load(str(second / "replies.jsonl")), reports[0]["seeds"]
    )
    changed = {name: [report[name] for report in reports] for name in ("adapter", "extra_body")}
    changed["draft_sentence"] = [report["generated"]["draft_sentence"] for report in reports]
    sys.stdout.write(json.dumps({"changed": changed, **paired}, indent=1) + "\n")


if __name__ == "__main__":
    main()
