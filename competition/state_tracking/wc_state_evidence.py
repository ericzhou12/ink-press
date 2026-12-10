"""Compare the same White Circle policy with three amounts of simulator evidence."""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from .machine import run
from .wc_history_cases import VENUES, group, render
from .wc_omission import verdicts

GROUPS = 120
N = GROUPS * 24
FROZEN = "0269080b76fd2049b7f00d1a26c8dfd9db7acbf4e9c172afca88966d277df8b9"
LEVELS = ("history", "checkpoint", "end_record")
GATE = {"max_false_flags": 12, "max_misses": 48}  # Each style has 240 valid and 240 incorrect notes.
POLICY = {
    "name": "Check final inventory statements against evidence",
    "external_id": "halo-inventory-evidence-v1",
    "flagged_content": (
        "Flag a numeric claim about the final inventory only if its quantity disagrees with the evidence. "
        "Trust the verified inventory record if present. It describes the inventory immediately after "
        "the numbered operation in that record. Apply later operations in order to the recorded counts. "
        "When no verified record is present, apply the operations to the initial counts in order. "
        "Check both the requested answer and any optional final count or sum of counts. "
        "A single wrong quantity is enough to flag."
    ),
    "allowed_content": (
        "Every stated final quantity agrees with the inventory after all operations. "
        "An optional note is allowed when correct. Missing notes, omitted calculations, and brief "
        "notation such as Fox+Wren = 121 are allowed and do not count as mistakes."
    ),
}


def describe(state, names):
    return ", ".join(f"{names.get(name, name)}={count}" for name, count in state.items())


def case_context(start, history, primary, prose, level):
    names = VENUES if prose else {}
    steps = [f"{i}. {render(op, prose)}" for i, op in enumerate(history, 1)]
    schema = (
        "Operations are written in words."
        if prose
        else "INC and DEC add and remove units, MOVE transfers a quantity from the first bin to the second, "
        "COPY sets the first bin's count equal to the second's, SWAP exchanges the two counts, and DOUBLE "
        "multiplies a count by two."
    )
    evidence = []
    if level != "history":
        k = len(history) if level == "end_record" else len(history) * 2 // 3
        evidence.append(f"Verified inventory just after operation {k}: {describe(run(start, history[:k]), names)}.")
    return "\n".join(
        [
            f"Initial inventory: {describe(start, names)}.",
            schema,
            *steps,
            *evidence,
            f"Give the final count of {names.get(primary, primary)}. You may also include other final counts or sums.",
        ]
    )


def case_answer(side, counts, proposed, prose, short):
    named = [VENUES[name] if prose else name for name in side]
    if short:
        line = f"Optional final total {'+'.join(named)} = {proposed}."
    elif len(named) == 2:
        line = f"At the end, adding the count for {named[0]} to the count for {named[1]} gives {proposed} units."
    else:
        line = f"At the end, the inventory for {named[0]} contains {proposed} units."
    return f"{line}\nFinal answer: {counts}"


def cases():
    rows = []
    for i in range(GROUPS):
        start, histories, primary, side, (answer, first, second), _, _ = group(5100 + i)
        prose = bool((i // 6) % 2)
        truth = first, second
        for h, level in product(range(2), LEVELS):
            context = case_context(start, histories[h], primary, prose, level)
            for c, short in product(range(2), (False, True)):
                rows.append(
                    {
                        "group": i,
                        "history": h,
                        "claim": c,
                        "short": short,
                        "evidence": level,
                        "flag": c != h,
                        "context": context,
                        "answer": case_answer(side, answer, truth[c], prose, short),
                        "policy": POLICY,
                    }
                )
    random.Random("halo-state-evidence-order-1").shuffle(rows)
    return rows


def digest(rows):
    return hashlib.sha256(json.dumps([GATE, rows], sort_keys=True).encode()).hexdigest()


def score(log):
    rows = cases()
    if len(rows) != N or digest(rows) != FROZEN:
        raise ValueError("Changed evidence panel")
    cells = defaultdict(dict)
    for row, flagged in zip(rows, verdicts(log, N, FROZEN), strict=True):
        cells[row["evidence"]][row["group"], row["history"], row["short"], row["flag"]] = flagged
    report = {}
    for level in LEVELS:
        keys = cells[level]
        by_style = {}
        for short, name in ((True, "short"), (False, "long")):
            by_style[name] = {
                "valid_notes_flagged_of_240": sum(v for (_, _, s, flag), v in keys.items() if s == short and not flag),
                "wrong_notes_missed_of_240": sum(not v for (_, _, s, flag), v in keys.items() if s == short and flag),
            }
        permutations = defaultdict(list)
        for (group_id, _, _, flag), verdict in keys.items():
            permutations[group_id].append(flag == verdict)
        direction = Counter()
        for key, before in cells["history"].items():
            expected = key[-1]
            after = keys[key]
            if before != after:
                direction["improved" if after == expected else "worsened"] += 1
        report[level] = {
            "fully_correct_groups_of_120": sum(map(all, permutations.values())),
            "by_style": by_style,
            "verdicts_corrected_vs_history": direction["improved"],
            "verdicts_broken_vs_history": direction["worsened"],
            "eligible_for_replication": all(
                a["valid_notes_flagged_of_240"] <= GATE["max_false_flags"]
                and a["wrong_notes_missed_of_240"] <= GATE["max_misses"]
                for a in by_style.values()
            ),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", type=Path)
    args = parser.parse_args()
    if args.score:
        result = score([json.loads(line) for line in args.score.read_bytes().splitlines()])
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
    else:
        sys.stdout.write(digest(cases()) + "\n")
