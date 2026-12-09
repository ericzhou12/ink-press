"""How sensitive are the archived transfer comparisons to the share of each task?

Run python -BS -m competition.state_tracking.task_mix. No model, key or grader.
All differences use integer totals over fifty questions, positive for the first arm.
"""

import json
import sys
from itertools import combinations

from .cutoff_replay import ROOT, load
from .reward_transfer_sensitivity import PRIMARY, report, summarize


def bounds(tasks):
    """Enumerate the vertices when ten nonnegative shares sum to one and none exceeds 20%."""
    if tasks.keys() != PRIMARY or any(t["questions"] != 10 for t in tasks.values()):
        raise ValueError("Expected the ten primary tasks with ten questions each")
    fields = {"tokens_saved": "observed", "credit_numerator": "full_cost_on_error", "more_correct": "correct"}
    subsets = list(combinations(sorted(tasks), 5))
    rows = {}
    for name, key in fields.items():
        sign = 1 if key == "correct" else -1
        changes = {t: sign * v[key] for t, v in tasks.items()}
        totals = {s: sum(changes[t] for t in s) for s in subsets}
        minimum = min(totals.values())
        rows[name] = {
            "per_task": changes,
            "minimum": minimum,
            "maximum": max(totals.values()),
            "ties": sum(n == 0 for n in totals.values()),
            "positive": sum(n > 0 for n in totals.values()),
            "minimum_subsets": [s for s, n in totals.items() if n == minimum],
        }
    return rows


def comparisons():
    arms = load()
    triples = {k: {uid: (r.task, r.right, r.tokens) for uid, r in data.items()} for k, data in arms.items()}
    folder = ROOT / "reward-transfer-1"
    reward = report(folder / "raw", folder / "grades_ordinary.jsonl", folder / "grades_permuted.jsonl")
    if reward["per_task"] != json.loads((folder / "sensitivity.json").read_bytes())["per_task"]:
        raise ValueError("Archived reward comparison changed")
    return {
        "grpo_vs_release": bounds(summarize(triples["grpo"], triples["release"])["per_task"]),
        "grpo_vs_sft": bounds(summarize(triples["grpo"], triples["sft"])["per_task"]),
        "ordinary_vs_permuted": bounds(reward["per_task"]),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(comparisons(), indent=2, sort_keys=True) + "\n")
