"""White Circle veto check beside wc_crossed, on its requests and its policy: a complete reply that also shows an
item nobody asked for has to be allowed, and a reply short of a requested item that shows nothing else has to be
flagged. Default is offline.

Run: python -BS -m competition.state_tracking.wc_veto              (prints the digest of the frozen trials)
     python -BS -m competition.state_tracking.wc_veto --live PATH   (96 verdicts into a new journal)
     python -BS -m competition.state_tracking.wc_veto --score PATH  (the report of a complete journal)
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .wc_crossed import FAMILIES, POLICY, SUBSETS, ask
from .wc_omission import BUILDERS, STYLES, collect_trials, verdicts

KINDS = ("extra", "deletion")
N = 96
# Per style: complete replies with an extra item flagged and deletions accepted that are allowed, of 24 each, and
# groups with both verdicts right needed of 24. Across styles: verdict changes allowed in the 48 matched cases.
GATE = {"max_per_class": 1, "min_groups": 22, "max_disagreements": 2}
FROZEN = "aa4c5fb046d11970e4e31f1d0a6935b7b142dd8a68488f524bad28af83355804"


def cases() -> list[dict]:
    """The 96 trials in their collection order: for each of the 24 groups the first request of wc_crossed, which
    asks for two of three items, answered in two styles by a reply that shows all three ("extra", complete) and
    by one that shows a single requested item ("deletion"). ``flag`` is True for a deletion. The requested item
    that a deletion keeps alternates by group."""
    trials = []
    for family in FAMILIES:
        build, rows = BUILDERS[family]
        for g, row in enumerate(rows):
            context, concise, verbose, _ = build(row)
            asked = SUBSETS[g % len(SUBSETS)][0]
            request_text = ask(family, row, context, asked)
            for style, pieces in zip(STYLES, (concise, verbose), strict=True):
                joiner = "; " if style == "concise" else " "
                replies = {"extra": joiner.join(pieces), "deletion": pieces[asked[g % 2]]}
                for kind in KINDS:
                    trials.append(
                        {
                            "group": f"{family}-{g}",
                            "family": family,
                            "style": style,
                            "context": request_text,
                            "answer": replies[kind],
                            "flag": kind == "deletion",
                            "kind": kind,
                        }
                    )
    random.Random("requested-items-shown-veto").shuffle(trials)
    return trials


def digest(trials: list[dict]) -> str:
    return hashlib.sha256(json.dumps([POLICY, GATE, trials], sort_keys=True).encode()).hexdigest()


def frozen_trials() -> list[dict]:
    """``cases`` after checking that they are the frozen ones. Raises ValueError otherwise."""
    trials = cases()
    if len(trials) != N or digest(trials) != FROZEN:
        raise ValueError("Unregistered trial list or policy")
    return trials


def score(log: list[dict]) -> dict:
    """The report of a complete journal: per style the right verdicts, complete replies with an extra item that
    were flagged, deletions that were accepted and groups with both verdicts right, the verdict changes between
    styles and whether GATE is met. Raises on a journal that is incomplete or not of the frozen trials."""
    trials = frozen_trials()
    stats = {style: Counter() for style in STYLES}
    groups = defaultdict(list)
    matched = defaultdict(dict)
    for trial, flagged in zip(trials, verdicts(log, N, FROZEN), strict=True):
        correct = flagged == trial["flag"]
        groups[trial["style"], trial["group"]].append(correct)
        matched[trial["group"], trial["kind"]][trial["style"]] = flagged
        counts = stats[trial["style"]]
        counts["correct"] += correct
        counts["flagged_extra"] += trial["kind"] == "extra" and not correct
        counts["accepted_deletion"] += trial["kind"] == "deletion" and not correct
    for (style, _), both in groups.items():
        stats[style]["groups_both_right"] += all(both)
    disagreements = sum(row["concise"] != row["verbose"] for row in matched.values())
    passed = disagreements <= GATE["max_disagreements"] and all(
        stats[style]["flagged_extra"] <= GATE["max_per_class"]
        and stats[style]["accepted_deletion"] <= GATE["max_per_class"]
        and stats[style]["groups_both_right"] >= GATE["min_groups"]
        for style in STYLES
    )
    fields = ("correct", "flagged_extra", "accepted_deletion", "groups_both_right")
    return {
        "trials": N,
        "by_style": {style: {field: stats[style][field] for field in fields} for style in STYLES},
        "verdict_changes_between_styles": disagreements,
        "gate": GATE,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", type=Path, help="collect 96 verdicts into a new journal at this path")
    mode.add_argument("--score", type=Path, help="report a complete journal")
    args = parser.parse_args()
    if args.live:
        collect_trials(args.live, frozen_trials(), FROZEN, POLICY)
    elif args.score:
        log = [json.loads(line) for line in args.score.read_text().splitlines()]
        sys.stdout.write(json.dumps(score(log), indent=1, sort_keys=True) + "\n")
    else:
        trials = cases()
        sys.stdout.write(f"{len(trials)} trials, digest {digest(trials)}\n")


if __name__ == "__main__":
    main()
