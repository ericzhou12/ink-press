"""Compare the spread of three attempts at the same question in the archived H200 jobs."""

import json
import sys
from fractions import Fraction
from itertools import combinations
from statistics import mean, median

from .paired_readout import SEEDS
from .readout import is_right
from .request_time import layouts


def measurements(items, arms, field, seeds=SEEDS):
    """Record absolute range, relative range and success on every draw, separately for each model."""

    def measure(item, arm):
        draws = [arm[item["item_id"], seed] for seed in seeds]
        values = [Fraction(str(r[field])) for r in draws]
        width = max(values) - min(values)
        return width, width / min(values), all(is_right(item, r) for r in draws)

    return [(item["set_id"], *(measure(item, arm) for arm in arms)) for item in items]


def success_ranges(rows):
    return [sorted(row[i][1] for row in rows if row[i][2]) for i in (1, 2)]


def never_behind(a, b):
    """The kth success for GRPO must need at most as much tolerance as the kth for the release."""
    return len(b) >= len(a) and all(y <= x for x, y in zip(a, b, strict=False))


def summarize(rows):
    """Require all answers correct at each tolerance. Keep failures in the denominator."""
    arms = [[r[i] for r in rows] for i in (1, 2)]
    a, b = success_ranges(rows)
    return {
        "all_correct": [len(a), len(b)],
        "by_percent": {p: [sum(x <= Fraction(p, 100) for x in side) for side in (a, b)] for p in (5, 10, 20, 30, 50)},
        "never_behind": never_behind(a, b),
        "questions": len(rows),
        "median_range": [float(median(x[0] for x in arm)) for arm in arms],
        "median_relative_range": [float(median(x[1] for x in arm)) for arm in arms],
        "narrower_relative": sum(b[1] < a[1] for _, a, b in rows),
        "wider_relative": sum(b[1] > a[1] for _, a, b in rows),
    }


def analyze(items, arms, field):
    rows = measurements(items, arms, field)
    groups = sorted({r[0] for r in rows})
    exceptions = {}
    for n in (1, 2, 3):
        exceptions[n] = []
        for omit in combinations(groups, n):
            kept = [row for row in rows if row[0] not in omit]
            if not never_behind(*success_ranges(kept)):
                exceptions[n].append(omit)
    return {
        "all": summarize(rows),
        "six_correct": summarize([r for r in rows if r[1][2] and r[2][2]]),
        "mean_relative_change_by_set": {g: float(mean(b[1] - a[1] for key, a, b in rows if key == g)) for g in groups},
        "omissions_breaking_dominance": exceptions,
        "two_draws": {
            f"{i},{j}": summarize(measurements(items, arms, field, (i, j))) for i, j in combinations(SEEDS, 2)
        },
    }


def report():
    items, jobs = layouts()
    return {
        "tokens": analyze(items, jobs["single_job"], "completion_tokens"),
        **{name: analyze(items, arms, "seconds") for name, arms in jobs.items()},
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2, allow_nan=False) + "\n")
