"""Do two identical instructions leave distinct, history-specific numbers in written work?

Retrospective text audit. Run python -BS -m competition.state_tracking.same_instruction.
"""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations

from .budget_frontier import archive
from .machine import run
from .named_updates import archives
from .written_updates import DIGITS, LABEL, updates


def pairs(items):
    """Choose pairs using only programs and prompts, with no access to model replies."""
    groups = defaultdict(list)
    for item in items:
        groups[item["set_id"]].append(item)
    for group, rows in sorted(groups.items()):
        rows.sort(key=lambda r: r["depth"])
        first = rows[0]
        if len(rows) != 6 or len({r["depth"] for r in rows}) != 6:
            raise ValueError("Expected six variants per set")
        by_step = defaultdict(list)
        for row in rows:
            state = row["program"]["start"]
            prompt = row["messages"][1]["content"]
            lines = prompt.splitlines()
            original = first["messages"][1]["content"].splitlines()
            if (
                state != first["program"]["start"]
                or row["query"] != first["query"]
                or lines[0] != original[0]
                or lines[13:] != original[13:]
                or len(row["program"]["operations"]) != 12
            ):
                raise ValueError("Unmatched questions")
            forbidden = set(map(int, DIGITS.findall(prompt))) | {int(row["expected"])}
            for i, (op, (_, _, on_path)) in enumerate(zip(row["program"]["operations"], updates(row), strict=True), 1):
                name = op["bins"][0]
                old = state[name]
                state = run(state, [op])
                if op["kind"] in {"add", "remove", "double"}:
                    key = (i, lines[i], name, op["kind"], op.get("amount"))
                    by_step[key].append((row["item_id"], old, state[name], on_path, forbidden))
        for (step, *_), candidates in sorted(by_step.items()):
            for (a, x, u, p, f), (b, y, v, q, g) in combinations(candidates, 2):
                if u != v:
                    strict = not (p or q or {u, v} & (f | g | {x, y}))
                    yield group, step, a, b, u, v, strict


def fragments(text):
    """First segment for each label up to the next label or physical newline. Never consult the targets."""
    result = {}
    for line in text.splitlines():
        labels = list(LABEL.finditer(line))
        for i, label in enumerate(labels):
            end = labels[i + 1].start() if i + 1 < len(labels) else len(line)
            result.setdefault(int(label[1]), line[label.end() : end])
    return result


def read(text):
    return {i: tuple(map(int, DIGITS.findall(part))) for i, part in fragments(text).items()}


def outcomes(left, right, u, v):
    """Keep missing, ambiguous and reversed readings in the denominator."""
    return {
        "distinct": u in left and v not in left and v in right and u not in right,
        "swapped": v in left and u not in left and u in right and v not in right,
        "last": left[-1:] == (u,) and right[-1:] == (v,),
        "missing": not left or not right,
    }


def evaluate(cases, arms):
    selected = [c for c in cases if c[-1]]
    unique = {}
    for c in selected:
        unique.setdefault(c[0], c)
    panels = {"all": cases, "strict": selected, "first_per_set": list(unique.values())}
    result = {}
    for name, panel in panels.items():
        result[name] = {
            "pairs": len(panel),
            "sets": len({c[0] for c in panel}),
            "questions": len({k for c in panel for k in c[2:4]}),
            "lines": len({(k, c[1]) for c in panel for k in c[2:4]}),
            "counts": {},
        }
    for arm, rows in arms.items():
        parsed = {key: read(row["reasoning"] or "") for key, row in rows.items()}
        for seed in sorted({s for _, s in parsed}):
            for name, panel in panels.items():
                counts = Counter()
                for _, step, a, b, u, v, _ in panel:
                    x, y = (parsed[key, seed].get(step, ()) for key in (a, b))
                    counts.update(outcomes(x, y, u, v))
                result[name]["counts"][f"{arm}/{seed}"] = dict(counts)
    return result


def panels():
    items, paired, rank, fresh, arms = archives()
    dev, models = archive()
    if list(dev.values()) != items:
        raise ValueError("Development roster changed")
    return {
        "development": (items, paired | rank | {"sampled_sft": models["e-sft-2"]}),
        "seed_stability": (fresh, arms),
    }


def audit():
    return {k: evaluate(list(pairs(items)), arms) for k, (items, arms) in panels().items()}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), sort_keys=True, indent=2) + "\n")
