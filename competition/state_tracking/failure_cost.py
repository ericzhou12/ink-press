"""What error penalties and task weights erase the token saving on the archived Gym panel?

Run python -BS -m competition.state_tracking.failure_cost. Uses three aggregate tables only.
"""

import json
import sys
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import NamedTuple

from .reward_transfer_sensitivity import LIMIT, PRIMARY, SEPARATE

ROOT = Path(__file__).parent / "results"
PINS = {
    "gym-transfer-1": "ca5f21a904e69468a8e354e065014ec8884f7075c5632bf42a4995826f686c2d",
    "gym-sft-1": "e16c2be362640a2bff87a05f5f450d0e5786a880e9170ca040b66c1f43518841",
    "reward-transfer-1": "3317880273bee39244b10bf74940800ef8a6c052dcc6519a139985bc7359e428",
}
COLUMNS = {
    "gym-transfer-1": ("release", "adapter"),
    "gym-sft-1": ("sft", "grpo"),
    "reward-transfer-1": ("ordinary", "permuted"),
}
SETTINGS = ((0, 0), (LIMIT, LIMIT), (2 * LIMIT, 2 * LIMIT), (2 * LIMIT, LIMIT))
PAIRS = (("grpo", "sft"), ("grpo", "release"), ("sft", "release"), ("ordinary", "permuted"))


class Counts(NamedTuple):
    tokens: int
    wrong_stop: int
    cutoff: int

    def cost(self, wrong, cutoff):
        if not 0 <= cutoff <= wrong:
            raise ValueError("Expected 0 <= cutoff penalty <= wrong-stop penalty")
        return self.tokens + wrong * self.wrong_stop + cutoff * self.cutoff


def total(rows):
    return Counts(*(sum(col) for col in zip(*rows, strict=True)))


def counts(row, arm, n):
    good, cut = row[arm + "_right"], row[arm + "_cut_off"]
    tokens = row[arm + "_tokens"] * n
    if (
        row["questions"] != n
        or type(good) is not int
        or type(cut) is not int
        or min(good, cut, n - good - cut) < 0
        or int(tokens) != tokens
        or not cut * LIMIT + n - cut <= tokens <= n * LIMIT
    ):
        raise ValueError("Invalid task totals")
    return Counts(int(tokens), n - good - cut, cut)


def panels(root=ROOT):
    arms = {}
    for name, pin in PINS.items():
        raw = (root / name / "readout.json").read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"Unexpected report for {name}")
        report = json.loads(raw, parse_float=Decimal)
        rows = report["by_task"]
        if rows.keys() != PRIMARY | SEPARATE:
            raise ValueError("Unexpected task roster")
        for col in COLUMNS[name]:
            arm = "grpo" if col == "adapter" else col
            tasks = {k: counts(rows[k], col, 10) for k in sorted(PRIMARY)}
            if (
                total(tasks.values()) != counts(report["primary_100"], col, 100)
                or arms.setdefault(arm, tasks) != tasks
            ):
                raise ValueError("Task totals disagree with the primary table or the other GRPO report")
    return arms


def to_tie(margins):
    """Minimum total variation from uniform shares to a tie, or None if every mix strictly agrees."""
    n = len(margins)
    if not n:
        raise ValueError("No task margins")
    gap = sum(margins.values())
    if not gap:
        return {"shift": "0", "moves": []}
    # Work in units of one initial task share. Orient the comparison toward the current winner.
    ordered = sorted((v if gap > 0 else -v, k) for k, v in margins.items())
    low, dest = ordered[0]
    if low > 0:
        return None
    remaining = abs(gap)
    moved, moves = Fraction(0), []
    for high, src in reversed(ordered):
        if not remaining:
            break
        amount = min(Fraction(1), Fraction(remaining, high - low))
        moved += amount
        moves.append([src, dest, str(amount / n)])
        remaining -= amount * (high - low)
    return {"shift": str(moved / n), "moves": moves}


def scenario(first, second, wrong, cutoff):
    if first.keys() != second.keys() or first.keys() != PRIMARY:
        raise ValueError("Expected paired primary tasks")
    savings = {k: second[k].cost(wrong, cutoff) - first[k].cost(wrong, cutoff) for k in first}
    net = sum(savings.values())
    omissions = {}
    for n in (1, 2):
        values = [net - sum(savings[k] for k in omit) for omit in combinations(savings, n)]
        omissions[str(n)] = {
            "lower_cost_for_first": sum(v > 0 for v in values),
            "ties": values.count(0),
            "total": len(values),
            "smallest_saving": min(values),
            "largest_saving": max(values),
        }
    return {
        "wrong_penalty": wrong,
        "cutoff_penalty": cutoff,
        "saved": net,
        "omitting": omissions,
        "nearest_tie": to_tie(savings),
    }


def report():
    arms = panels()
    return {
        "primary_100": {arm: total(tasks.values())._asdict() for arm, tasks in arms.items()},
        "comparisons": {f"{a}_vs_{b}": [scenario(arms[a], arms[b], w, c) for w, c in SETTINGS] for a, b in PAIRS},
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2, sort_keys=True) + "\n")
