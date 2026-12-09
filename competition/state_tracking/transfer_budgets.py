"""Check all retrospective token thresholds against sealed Reasoning Gym grades.

python -BS -m competition.state_tracking.transfer_budgets
No answer keys, regrading, inference or selection of new checkpoints.
"""

import json
import sys
from hashlib import sha256
from itertools import accumulate, combinations, groupby

from .cutoff_replay import ROOT, load
from .gym_paired_recount import side
from .reward_transfer_audit import audit
from .reward_transfer_sensitivity import LIMIT, PRIMARY, REQUEST_SHA, SEPARATE, read, validate

REWARD_PINS = {
    "ordinary": (
        "e9422caf2e61ab7e27c6ad9bef523dc7629d5dcef9636194f133c99da5ba5126",
        "570f149aebfa8da1b43824a4c595971fa74944295689c99779145e5c662cd0ee",
    ),
    "permuted": (
        "d52f68e7e19d2491b9b769be89496aa41c4b98f6a9c01294311a6d616df4a5a9",
        "5b148dfeccf3084537a24fb5fb0e790f24234543cf1fd9996d0b92f5cb2e18e2",
    ),
}
MATCHES = (("ordinary", "permuted"), ("grpo", "release"), ("grpo", "sft"))
BUDGETS = (128, 256, 512, 768, 1024, LIMIT)


def panels():
    arms = load()
    folder = ROOT / "reward-transfer-1"
    raw = folder / "raw"
    audit(raw)
    ids = validate((raw / "inputs.jsonl").read_bytes(), REQUEST_SHA)
    for name, hashes in REWARD_PINS.items():
        paths = (raw / name / "replies.jsonl", folder / f"grades_{name}.jsonl")
        if tuple(sha256(p.read_bytes()).hexdigest() for p in paths) != hashes:
            raise ValueError("Sealed reward comparison changed")
        arms[name] = side(ids, *map(read, paths))
    return arms


def curves(rows):
    """A successful reply starts counting at its inclusive generated length."""
    counts = {task: [0] * (LIMIT + 1) for task in sorted(PRIMARY)}
    for row in rows.values():
        if row.task in SEPARATE:
            continue
        if row.right:
            counts[row.task][row.tokens] += 1
    return {k: list(accumulate(v)) for k, v in counts.items()}


def intervals(values):
    def sign(i):
        return (values[i] > 0) - (values[i] < 0)

    return [[g[0], g[-1], s] for s, group in groupby(range(len(values)), sign) if (g := list(group))]


def compare(first, second):
    if first.keys() != second.keys() or any(first[k].task != second[k].task for k in first):
        raise ValueError("Unpaired questions")
    left, right = curves(first), curves(second)
    tasks = sorted(PRIMARY)
    deltas = {t: [a - b for a, b in zip(left[t], right[t], strict=True)] for t in tasks}
    total = list(map(sum, zip(*deltas.values(), strict=True)))
    out = {
        "counts": {b: [sum(c[b] for c in arm.values()) for arm in (left, right)] for b in BUDGETS},
        "intervals": intervals(total),
        "higher": sum(x > 0 for x in total),
        "lower": sum(x < 0 for x in total),
        "area_difference": sum(total[:-1]),
    }
    for n in (1, 2):
        failures = []
        worst = total.copy()
        tested = 0
        for exc in combinations(tasks, n):
            tested += 1
            diff = [v - sum(deltas[t][i] for t in exc) for i, v in enumerate(total)]
            worst = list(map(min, worst, diff))
            if min(diff) < 0:
                failures.append(
                    {
                        "excluded": list(exc),
                        "first_loss": next(i for i, v in enumerate(diff) if v < 0),
                        "minimum": min(diff),
                    }
                )
        out[f"omit_{n}"] = {
            "never_lower": tested - len(failures),
            "tested": tested,
            "failures": failures,
            "worst_intervals": intervals(worst),
            "minimum_at_budget": {b: worst[b] for b in BUDGETS},
        }
    return out


def report():
    arms = panels()
    return {f"{a}_vs_{b}": compare(arms[a], arms[b]) for a, b in MATCHES}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2, allow_nan=False) + "\n")
