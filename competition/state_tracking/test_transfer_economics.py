"""Recount exploratory decision checks without generating, regrading or sending any replies."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from .pool import grpo_rows, split_by_set
from .readout import load
from .test_gym_transfer_readout import PRIMARY, paired_grades

RESULTS = Path(__file__).parent / "results"


def test_what_visible_answers_can_distinguish():
    pool = RESULTS / "pool-st-1"
    items = load(str(pool / "train_items.jsonl"))
    rows = grpo_rows(items, load(str(pool / "replies.jsonl")), "credit")
    train, valid = split_by_set(items, rows, validation_sets=3)
    assert (len(train), len(valid)) == (282, 18)
    groups = Counter()
    pairs = Counter()
    for row in train:
        messages = []
        for completion in row["completions"]:
            (message,) = completion
            assert set(message) == {"role", "content", "reasoning_content"}
            assert message["role"] == "assistant" and isinstance(message["content"], str)
            messages.append(message)
        assert len(messages) == len(row["rewards"]) == 8
        assert len({m["reasoning_content"] for m in messages}) == 8
        groups[len({m["content"] for m in messages})] += 1
        for i, j in combinations(range(8), 2):
            if row["rewards"][i] != row["rewards"][j]:
                pairs[messages[i]["content"] == messages[j]["content"]] += 1
    assert groups == {1: 280, 2: 2}
    assert pairs == {True: 7798, False: 19}


def test_saved_correct_answers_by_threshold():
    rows = [p for p in paired_grades() if p[0] in PRIMARY]
    assert len(rows) == 100
    expected = {256: (42, 45), 512: (64, 71), 768: (78, 87), 1024: (90, 94), 1536: (95, 95)}
    for cap, counts in expected.items():
        before = sum(left and a <= cap for _, left, _, a, _, _, _ in rows)
        after = sum(right and b <= cap for _, _, right, _, b, _, _ in rows)
        assert (before, after) == counts
    gains = Counter()
    losses = Counter()
    for task, left, right, a, b, _, _ in rows:
        x, y = left and a <= 768, right and b <= 768
        if x != y:
            (gains if y else losses)[task] += 1
    assert (gains.total(), losses.total()) == (12, 3)
    delta = {task: gains[task] - losses[task] for task in PRIMARY}
    assert sum(delta.values()) == 9
    assert (delta["binary_alternation"], delta["string_splitting"]) == (5, 4)
    assert (min(9 - d for d in delta.values()), max(9 - d for d in delta.values())) == (4, 10)


@pytest.mark.parametrize(
    ("base", "adapter", "n", "output", "total", "seconds"),
    [
        ("crux-o-2/release/replies", "crux-o-2/grpo/replies", 64, 25.87, 19.02, 5.04),
        ("math-guard-1/release_replies", "math-guard-1/e-grpo-1_replies", 50, 19.18, 16.53, 15.50),
        ("gym-transfer-1/raw/release/replies", "gym-transfer-1/raw/grpo/replies", 100, 24.80, 19.11, 15.91),
    ],
)
def test_relative_savings_by_unit(base, adapter, n, output, total, seconds):
    keep = None
    if base.startswith("gym-transfer-1/"):
        grades = load(str(RESULTS / "gym-transfer-1" / "grades_release.jsonl"))
        keep = {g["item_id"] for g in grades if g["task"] in PRIMARY}
    totals = []
    for name in (base, adapter):
        rows = [r for r in load(str(RESULTS / f"{name}.jsonl")) if keep is None or r["item_id"] in keep]
        assert len(rows) == n and all(not r["error"] for r in rows)
        prompts = {(r["item_id"], r["seed"]): r["prompt_tokens"] for r in rows}
        assert len(prompts) == n
        completions = sum(r["completion_tokens"] for r in rows)
        totals.append((prompts, completions, completions + sum(prompts.values()), sum(r["seconds"] for r in rows)))
    assert totals[0][0] == totals[1][0]
    savings = [round(100 * (1 - b / a), 2) for a, b in zip(totals[0][1:], totals[1][1:], strict=True)]
    assert savings == [output, total, seconds]
