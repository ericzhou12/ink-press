"""Items from Reasoning Gym: which seeds a split draws, what an item keeps, and what counts as right."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys

import pytest

from . import gym_tasks
from .gym_tasks import (
    ANSWER_ONLY,
    BUDGETS,
    SCORED_ONLY,
    SPLIT_SEEDS,
    SPLITS,
    TASKS,
    TRAINING,
    build_items,
    grade,
    usable,
)

SAMPLE = {name: TASKS[name] for name in ("chain_sum", "rotten_oranges", "string_splitting", "ab")}


def reply(item: dict, text: str, finish: str = "stop", error: str | None = None, seed: int = 0) -> dict:
    return {"item_id": item["item_id"], "seed": seed, "response": text, "finish_reason": finish, "error": error}


def test_a_bad_split_and_a_bad_size_are_refused_before_the_library_is_needed():
    with pytest.raises(ValueError, match="no split named"):
        build_items("test", 3)
    with pytest.raises(ValueError, match="1 to 10,000"):
        build_items("train", 0)
    with pytest.raises(ValueError, match="40,000 seeds in"):
        build_items("dev", 5, skip=40_001)
    assert len(set(SPLIT_SEEDS.values())) == len(SPLITS) and set(SPLIT_SEEDS) == set(SPLITS)
    gaps = sorted(SPLIT_SEEDS.values())
    assert all(b - a >= 60_000 for a, b in zip(gaps, gaps[1:], strict=False)), "a split's seeds end before the next"


def test_every_task_has_a_budget_and_no_task_is_both_trained_and_held_back():
    assert set(BUDGETS) == set(TASKS) and all(64 <= budget <= 1536 and budget % 64 == 0 for budget in BUDGETS.values())
    assert not set(TRAINING) & set(SCORED_ONLY) and set(TASKS) == set(TRAINING) | set(SCORED_ONLY)
    passed = sorted(
        [*TASKS, "calendar_arithmetic", "letter_counting", "maze", "string_insertion", "time_intervals"],
        key=lambda task: hashlib.sha256(task.encode()).hexdigest(),
    )
    kept_unseen_by_the_probes = set(passed[3::4])
    assert len(passed) == 17 and kept_unseen_by_the_probes - {"string_insertion"} < set(SCORED_ONLY)
    assert not kept_unseen_by_the_probes & set(TRAINING), "no task the probes kept unseen is trained on"


def test_a_key_the_library_rounded_and_a_blank_question_are_not_usable():
    rounded = {"question": "Calculate -686 / -( -611 + -394 + -1004 ).", "answer": "-1"}
    even = {"question": "Calculate ( 84 / -7 ) * 3 - -5.", "answer": "-31"}
    assert not usable("basic_arithmetic", rounded) and usable("basic_arithmetic", even)
    assert not usable("basic_arithmetic", {**even, "answer": "-30"})
    with pytest.raises(ValueError, match="not an arithmetic expression"):
        usable("basic_arithmetic", {"question": "Calculate 2 ** 3.", "answer": "8"})
    assert not usable("base_conversion", {"question": "convert the base-8 number  to base-15", "answer": ""})
    assert usable("base_conversion", {"question": "convert the base-8 number 17 to base-15", "answer": "10"})


def test_an_item_names_where_it_came_from_and_a_build_repeats():
    pytest.importorskip("reasoning_gym")
    items = build_items("train", 3, SAMPLE)
    assert items == build_items("train", 3, SAMPLE) and items[:3] == build_items(
        "train", 3, {"chain_sum": TASKS["chain_sum"]}
    )
    tag = hashlib.sha256(json.dumps(TASKS["chain_sum"], sort_keys=True).encode()).hexdigest()[:6]
    assert [item["item_id"] for item in items[:3]] == [f"train-gym-chain_sum-{tag}-{100_000 + i}" for i in range(3)]
    later = build_items("train", 3, {"chain_sum": TASKS["chain_sum"]}, skip=1_000)
    assert [item["source"]["seed"] for item in later] == [101_000, 101_001, 101_002]
    assert not {item["item_id"] for item in later} & {item["item_id"] for item in items}
    other = build_items("train", 3, {"chain_sum": {}})
    assert not {item["item_id"] for item in other} & {item["item_id"] for item in items}, "settings are in the id"
    assert len({item["item_id"] for item in items}) == len(items) == 3 * len(SAMPLE)
    for item in items:
        assert set(item) == {"item_id", "set_id", "family", "task", "split", "expected", "source", "messages"}
        assert item["messages"][1]["content"].endswith(f"\n\n{ANSWER_ONLY}")
        assert item["source"]["config"] == TASKS[item["task"]] and item["source"]["seed"] >= SPLIT_SEEDS["train"]
    sums = [item for item in items if item["task"] == "chain_sum"]
    assert all(len(re.findall(r"\d+", item["messages"][1]["content"])) >= 6 for item in sums), "six terms or more"


def test_the_splits_ask_different_questions():
    pytest.importorskip("reasoning_gym")
    asked = {split: {item["messages"][1]["content"] for item in build_items(split, 5, SAMPLE)} for split in SPLITS}
    assert all(len(questions) == 5 * len(SAMPLE) for questions in asked.values())
    assert (
        not asked["train"] & asked["dev"]
        and not asked["train"] & asked["heldout"]
        and not asked["dev"] & asked["heldout"]
    )


def test_only_a_finished_reply_with_full_marks_is_right():
    pytest.importorskip("reasoning_gym")
    items = build_items("dev", 2, SAMPLE)
    item = items[0]
    wrong = str(int(item["expected"]) + 1)
    replies = [
        reply(item, item["expected"]),
        reply(item, f"  {item['expected']}\n", seed=1),
        reply(item, wrong, seed=2),
        reply(item, f"The total is {item['expected']}.", seed=3),
        reply(item, item["expected"], finish="length", seed=4),
        reply(item, "", error="timeout", seed=5),
        reply(item, "", seed=6),
        reply(item, f"{item['expected']} {wrong}", seed=7),
    ]
    assert [g["right"] for g in grade(items, replies)] == [True, True, False, False, False, None, False, False]
    assert all(g["right"] for g in grade(items, [reply(i, i["expected"]) for i in items])), (
        "each oracle answer is right"
    )
    with pytest.raises(ValueError, match="two replies"):
        grade(items, [replies[0], replies[0]])
    with pytest.raises(ValueError, match="does not hold"):
        grade(items, [{**replies[0], "item_id": "dev-gym-chain_sum-000000-9999"}])
    moved = [{**item, "source": {**item["source"], "seed": item["source"]["seed"] + 1}}]
    with pytest.raises(ValueError, match="not the question that was asked"):
        grade(moved, [replies[0]])


def test_another_version_of_the_library_is_refused(monkeypatch):
    pytest.importorskip("reasoning_gym")
    monkeypatch.setattr(gym_tasks, "VERSION", "0.0.1")
    with pytest.raises(RuntimeError, match="pinned to 0.0.1"):
        build_items("train", 1, SAMPLE)


def test_every_task_draws_the_same_items_in_another_process(tmp_path):
    pytest.importorskip("reasoning_gym")
    built = []
    for hash_seed in ("1", "2"):
        out = tmp_path / f"items-{hash_seed}.jsonl"
        command = [sys.executable, "-m", "competition.state_tracking.gym_tasks", "build"]
        command += ["--split", "heldout", "--per-task", "2", "--out", str(out)]
        subprocess.run(command, check=True, capture_output=True, env={**os.environ, "PYTHONHASHSEED": hash_seed})
        built.append([json.loads(line) for line in out.read_text().splitlines()])
    assert built[0] == built[1] and {item["task"] for item in built[0]} == set(TASKS)
