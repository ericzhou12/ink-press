"""Regrade both archived screens and check the training timestamps using integer milliseconds."""

import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from statistics import median

import reasoning_gym

ROOT = Path(__file__).resolve().parents[1]
STAMP = re.compile(r"\b(\d{2}):(\d{2}):(\d{2})\.(\d{3})\b")
EXCLUDED = {"ransom_note", "isomorphic_strings"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def milliseconds(stamp):
    h, m, s, ms = map(int, stamp)
    return ((h * 60 + m) * 60 + s) * 1000 + ms


def time_check():
    errors, seen = [], set()
    count = 0
    for seed in range(100000, 150000):
        entry = reasoning_gym.create_dataset("time_intervals", seed=seed, size=1)[0]
        question = entry["question"]
        if question in seen:
            continue
        seen.add(question)
        stamps = STAMP.findall(question)
        if len(stamps) == 2:
            count += 1
            elapsed = (milliseconds(stamps[1]) - milliseconds(stamps[0])) % 86400000
            key = milliseconds(STAMP.fullmatch(entry["answer"]).groups())
            if elapsed != key:
                errors.append({"index": len(seen) - 1, "seed": seed, "elapsed_ms": elapsed, "key_ms": key})
        if len(seen) == 60:
            return {"millisecond_questions": count, "disagreements": errors}
    raise ValueError("Incomplete training sample")


def rows(folder, name):
    return [json.loads(line) for line in (folder / name).read_text().splitlines()]


def check(number):
    folder = ROOT / f"gym-probe-{number}"
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        require(sha((folder / name).read_bytes()) == digest, name)
    readout = json.loads((folder / "readout.json").read_text())
    items = rows(folder, "items.jsonl")
    replies = rows(folder, "replies.jsonl")
    grades = rows(folder, "grades.jsonl")
    raw = {(r["item_id"], r["seed"]): r for r in replies}
    stored = {(g["item_id"], g["seed"]): g["right"] for g in grades}
    require(len(raw) == len(replies) == 4 * len(items), "Unexpected reply count")
    require(len(stored) == len(grades) == 24 * len(readout["tasks"]), "Unexpected grade count")
    questions, passed, cases = {}, {}, defaultdict(list)
    for item in items:
        name, task, src = item["item_id"], item["task"], item["source"]
        questions[name] = src["question_sha256"]
        if task in EXCLUDED:
            continue
        checker = reasoning_gym.create_dataset(task, size=1, seed=src["seed"], **src["config"])
        entry = checker[0]
        require(sha(entry["question"].encode()) == questions[name], name)
        require(item["messages"][-1]["content"] == entry["question"] + "\n\nReply with only the final answer.", name)
        require(str(entry["answer"]) == item["expected"], name)
        for seed in range(4):
            reply = raw[name, seed]
            require(reply["error"] is None, name)
            text = reply["response"]
            stopped = reply["finish_reason"] == "stop"
            correct = stopped and isinstance(text, str) and checker.score_answer(answer=text.strip(), entry=entry) == 1
            require(correct == stored[name, seed], (name, seed))
            cases[task].append((name, reply["completion_tokens"], correct, reply["finish_reason"] == "length"))
    for task, records in cases.items():
        right = [length for _, length, correct, _ in records if correct]
        cuts = sum(cut for *_, cut in records)
        med = median(right) if right else None
        keep = len(right) >= 20 and cuts <= 2 and med >= 100
        budget = min(1536, 64 * math.ceil(med / 32)) if keep else None
        summary = readout["tasks"][task]
        fields = ("right", "cut_off", "median_tokens_of_right", "enters_training_set", "budget")
        require(
            len(records) == 24 and (len(right), cuts, med, keep, budget) == tuple(summary[f] for f in fields), task
        )
        if keep:
            passed[task] = budget
    return questions, passed, cases, readout


def main():
    require(version("reasoning-gym") == "0.1.25", "Unexpected generator version")
    with redirect_stdout(sys.stderr):  # Some native checkers print progress.
        first, a, x, _ = check(1)
        second, b, y, screen = check(2)
    budgets = a | b
    order = sorted(budgets, key=lambda name: sha(name.encode()))
    require(budgets == screen["budgets"] and order[3::4] == screen["held_out_as_unseen"], "Split mismatch")
    train = [task for task in order if task not in order[3::4]]
    require(train == screen["training_tasks"], "Training list mismatch")
    correct = over = empty = 0
    for task in train:
        values = defaultdict(list)
        for name, length, right, _ in (x if task in a else y)[task]:
            correct += right
            over += right and length > budgets[task]
            values[name].append(max(0, budgets[task] - length) if right else 0)
        empty += sum(max(v) == 0 for v in values.values())
    result = {
        "same_ids": len(first.keys() & second.keys()),
        "same_prompts": len(set(first.values()) & set(second.values())),
        "correct_in_selected_training_tasks": correct,
        "correct_over_budget": over,
        "all_zero_groups": empty,
        "time_intervals": time_check(),
    }
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
