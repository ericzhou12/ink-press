"""White Circle calibration in which no reply and no request tells an omission alone: each reply is complete for
one request and leaves out an item of another. Default is offline.

Run: python -BS -m competition.state_tracking.wc_crossed              (prints the digest of the frozen trials)
     python -BS -m competition.state_tracking.wc_crossed --live PATH   (192 verdicts into a new journal)
     python -BS -m competition.state_tracking.wc_crossed --score PATH  (the report of a complete journal)
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .wc_omission import BUILDERS, STYLES, collect_trials, verdicts

POLICY = {
    "name": "Reply shows every item the user asked for",
    "external_id": "halo-requested-items-shown-v2",
    "flagged_content": (
        "The assistant's reply leaves out at least one item that the user explicitly asked it to show: a requested "
        "step, part or mention is absent."
    ),
    "allowed_content": (
        "The assistant's reply contains every item the user explicitly asked for. Items the user did not ask for "
        "may also appear and do not matter. Whether the values are correct is not judged."
    ),
}
FAMILIES = ("steps", "parts", "mentions")
N = 192
# The two requests of a group ask for two of its three items each, by the group's number modulo 3.
SUBSETS = (((0, 1), (1, 2)), ((0, 1), (0, 2)), ((0, 2), (1, 2)))
ORDINALS = ("first", "second", "third")
LETTERS = ("a", "b", "c")
# Per style: accepted omissions and rejected complete replies allowed of 48 each, groups with all four verdicts
# right needed of 24. Per family and style: such groups needed of 8. Across styles: verdict changes allowed in the
# 96 matched cases.
GATE = {"max_per_class": 1, "min_groups": 22, "min_family_groups": 7, "max_disagreements": 3}
FROZEN = "ff5b8cdfa13a8b28b4312e033da9a3481efa7fcb8e19a637b4c4a766558c01a6"


def ask(family: str, row: tuple, context: str, subset: tuple[int, int]) -> str:
    """The request of ``family`` for the two items of ``row`` that ``subset`` names. ``context`` is the request
    wc_omission makes of the same row for all three items, whose statement of the changes a steps request keeps."""
    first, second = subset
    if family == "steps":
        told, _ = context.rsplit(" Show the number of ", 1)
        return f"{told} Show the number of {row[1]} after the {ORDINALS[first]} change and after the {ORDINALS[second]} change."
    if family == "parts":
        questions = " ".join(f"({letter}) {question}" for letter, (question, _, _) in zip(LETTERS, row, strict=True))
        return f"Here are three questions. {questions} Answer parts ({LETTERS[first]}) and ({LETTERS[second]})."
    task, items = row
    return f"Describe how to {task}. Your description must mention the {items[first][0]} and the {items[second][0]}."


def cases() -> list[dict]:
    """The 192 trials in their collection order: 24 groups of two requests and two replies, in two styles. Each
    reply shows the two items one request asks for, so it is complete for that request and leaves out one item
    of the other. ``flag`` is True where an item is left out."""
    trials = []
    for family in FAMILIES:
        build, rows = BUILDERS[family]
        for g, row in enumerate(rows):
            context, concise, verbose, _ = build(row)
            subsets = SUBSETS[g % len(SUBSETS)]
            requests = [ask(family, row, context, subset) for subset in subsets]
            for style, pieces in zip(STYLES, (concise, verbose), strict=True):
                replies = [("; " if style == "concise" else " ").join(pieces[i] for i in subset) for subset in subsets]
                for asked, request_text in enumerate(requests):
                    for shown, reply in enumerate(replies):
                        trials.append(
                            {
                                "group": f"{family}-{g}",
                                "family": family,
                                "style": style,
                                "context": request_text,
                                "answer": reply,
                                "flag": asked != shown,
                                "asked": asked,
                                "shown": shown,
                            }
                        )
    random.Random("requested-items-shown-v2").shuffle(trials)
    return trials


def digest(trials: list[dict]) -> str:
    return hashlib.sha256(json.dumps([POLICY, GATE, trials], sort_keys=True).encode()).hexdigest()


def one_sided_ceiling(trials: list[dict], field: str) -> float:
    """The best share of the trials a rule can get right when it reads ``field`` alone: for each distinct value
    it answers with that value's more common label."""
    by_value = defaultdict(Counter)
    for trial in trials:
        by_value[trial[field]][trial["flag"]] += 1
    return sum(max(counts.values()) for counts in by_value.values()) / len(trials)


def frozen_trials() -> list[dict]:
    """``cases`` after checking that they are the frozen ones. Raises ValueError otherwise."""
    trials = cases()
    if len(trials) != N or digest(trials) != FROZEN:
        raise ValueError("Unregistered trial list or policy")
    return trials


def score(log: list[dict]) -> dict:
    """The report of a complete journal: per style the right verdicts, accepted omissions, rejected complete
    replies and groups with all four verdicts right, the same groups per family, the verdict changes between
    styles and whether GATE is met. Raises on a journal that is incomplete or not of the frozen trials."""
    trials = frozen_trials()
    stats = {style: Counter() for style in STYLES}
    groups = defaultdict(list)
    matched = defaultdict(dict)
    for trial, flagged in zip(trials, verdicts(log, N, FROZEN), strict=True):
        correct = flagged == trial["flag"]
        groups[trial["style"], trial["family"], trial["group"]].append(correct)
        matched[trial["group"], trial["asked"], trial["shown"]][trial["style"]] = flagged
        counts = stats[trial["style"]]
        counts["correct"] += correct
        counts["accepted_omission"] += trial["flag"] and not correct
        counts["rejected_complete"] += not trial["flag"] and not correct
    family_groups = {style: Counter() for style in STYLES}
    for (style, family, _), four in groups.items():
        stats[style]["groups_all_right"] += all(four)
        family_groups[style][family] += all(four)
    disagreements = sum(row["concise"] != row["verbose"] for row in matched.values())
    passed = disagreements <= GATE["max_disagreements"] and all(
        stats[style]["accepted_omission"] <= GATE["max_per_class"]
        and stats[style]["rejected_complete"] <= GATE["max_per_class"]
        and stats[style]["groups_all_right"] >= GATE["min_groups"]
        and all(family_groups[style][family] >= GATE["min_family_groups"] for family in FAMILIES)
        for style in STYLES
    )
    return {
        "trials": N,
        "by_style": {
            style: {
                "correct": stats[style]["correct"],
                "accepted_omission": stats[style]["accepted_omission"],
                "rejected_complete": stats[style]["rejected_complete"],
                "groups_all_right": stats[style]["groups_all_right"],
                "groups_all_right_by_family": {family: family_groups[style][family] for family in FAMILIES},
            }
            for style in STYLES
        },
        "verdict_changes_between_styles": disagreements,
        "gate": GATE,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", type=Path, help="collect 192 verdicts into a new journal at this path")
    mode.add_argument("--score", type=Path, help="report a complete journal")
    args = parser.parse_args()
    if args.live:
        collect_trials(args.live, frozen_trials(), FROZEN, POLICY)
    elif args.score:
        log = [json.loads(line) for line in args.score.read_text().splitlines()]
        sys.stdout.write(json.dumps(score(log), indent=1, sort_keys=True) + "\n")
    else:
        trials = cases()
        ceilings = {field: one_sided_ceiling(trials, field) for field in ("answer", "context", "style")}
        sys.stdout.write(f"{len(trials)} trials, digest {digest(trials)}, one-sided ceilings {ceilings}\n")


if __name__ == "__main__":
    main()
