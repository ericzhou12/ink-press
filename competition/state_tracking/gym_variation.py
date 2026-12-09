"""How often do the archived hosted probes distinguish correctness from brevity?

Run python -BS -m competition.state_tracking.gym_variation. Reads training probes only.
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .gym_tasks import TRAINING

ROOT = Path(__file__).with_name("results")


def classify(samples):
    """Each sample is (registered grade, finish reason, generated tokens). Ignore ties for strict reversals."""
    if len(samples) != 4:
        raise ValueError("Expected four draws")
    right, wrong = [], []
    cuts = errors = 0
    for correct, finish, tokens in samples:
        if type(correct) is not bool or (correct and finish != "stop"):
            raise ValueError("Unexpected grade")
        if finish == "stop":
            if type(tokens) is not int or tokens <= 0:
                raise ValueError("Invalid length")
            (right if correct else wrong).append(tokens)
        elif finish == "length":
            cuts += 1
        elif finish == "error":
            errors += 1
        else:
            raise ValueError("Unknown finish reason")
    mixed = bool(right and wrong)
    clean = not cuts and not errors
    return Counter(
        groups=1,
        right=len(right),
        stopped_miss=len(wrong),
        cutoffs=cuts,
        errors=errors,
        mixed=int(mixed),
        mixed_all_stopped=int(mixed and clean),
        shortest_wrong=int(mixed and min(wrong) < min(right)),
        shortest_wrong_all_stopped=int(mixed and clean and min(wrong) < min(right)),
        any_wrong_shorter=int(mixed and min(wrong) < max(right)),
        shortest_tied=int(mixed and min(wrong) == min(right)),
    )


def probe(index):
    folder = ROOT / f"gym-probe-{index}"
    sha = json.loads((folder / "manifest.json").read_text())["sha256"]

    def read(name):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha[name]:
            raise ValueError(f"Changed probe file {name}")
        return data

    def keyed(name):
        rows = list(map(json.loads, read(name).splitlines()))
        keyed_rows = {(r["item_id"], r["seed"]): r for r in rows}
        if len(rows) != len(keyed_rows):
            raise ValueError("Duplicate draw")
        return keyed_rows

    replies, grades = keyed("replies.jsonl"), keyed("grades.jsonl")
    report = json.loads(read("readout.json"))
    items = list(map(json.loads, read("items.jsonl").splitlines()))
    expected = {(r["item_id"], s) for r in items for s in range(4)}
    excluded = {r["item_id"] for r in items if r["task"] in report.get("not_graded", {})}
    if set(replies) != expected or set(grades) != {k for k in expected if k[0] not in excluded}:
        raise ValueError("Probe coverage mismatch")
    by_task = defaultdict(Counter)
    for item in items:
        ident, task = item["item_id"], item["task"]
        if not ident.startswith("train-gym-") or item["source"]["seed"] not in range(100000, 200000):
            raise ValueError("Not a training question")
        if ident in excluded:
            continue
        group = []
        for seed in range(4):
            grade, raw = grades[ident, seed], replies[ident, seed]
            if grade["task"] != task or raw.get("malformed") or raw.get("error"):
                raise ValueError("Unexpected task or parser status")
            group.append((grade["right"], raw["finish_reason"], raw["completion_tokens"]))
        by_task[task].update(classify(group))
    for task, counts in by_task.items():
        if counts["groups"] != 6 or counts["right"] != report["tasks"][task]["right"]:
            raise ValueError("Disagreement with the original screen")
    return by_task, report.get("passed_at", {})


def audit():
    first, _ = probe(1)
    second, passed = probe(2)
    groups = {(i, task): v for i, tasks in enumerate((first, second), 1) for task, v in tasks.items()}
    selected = {(int(passed[task].split()[-1]), task) for task in TRAINING}
    # 15 through 20 of 24 is the entire inclusive 60–85% band at these sample sizes.
    band = {key for key, counts in groups.items() if 15 <= counts["right"] <= 20}
    out = {}
    for name, keys in (("all_graded", set(groups)), ("proposed_seven", selected), ("accuracy_band", band)):
        total = Counter()
        for key in sorted(keys):
            total.update(groups[key])
        out[name] = {"settings": [f"{i}/{task}" for i, task in sorted(keys)], **total}
    return out


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), sort_keys=True, indent=2) + "\n")
