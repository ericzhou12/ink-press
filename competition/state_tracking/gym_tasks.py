"""Items drawn from Reasoning Gym (Apache-2.0, arXiv 2505.24760): a fixed list of its tasks that are solved by
stepping through a process, generated at seeds that keep the three splits apart, and graded by its own checkers.

Reasoning Gym is not in the Halo image. Run where reasoning-gym==VERSION is installed:
  python -m competition.state_tracking.gym_tasks build --split train --per-task 6 --out items.jsonl
  python -m competition.state_tracking.gym_tasks grade --items items.jsonl --replies replies.jsonl --out grades.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from .readout import load

VERSION = "0.1.25"
SPLITS = ("train", "dev", "heldout")
# The first seed of each split. Reasoning Gym draws item i of a dataset from its seed plus i, so the splits stay
# apart as long as no split takes this many items of one task.
SPLIT_SEEDS = {"train": 100_000, "dev": 200_000, "heldout": 300_000}
SYSTEM = "You are a helpful assistant."
ANSWER_ONLY = "Reply with only the final answer."
# Task -> the settings that differ from the library's defaults. These are 16 of the 17 tasks on which the release
# passed the screen of results/gym-probe-1 or, at the easier setting given here, of results/gym-probe-2.
# Three tasks that fit the rule for a task are left out for defects in the library, whatever they scored:
# isomorphic_strings and ransom_note give a different question for the same seed from one Python process to the
# next, so an item cannot be drawn again to be graded, and time_intervals has answers that are a millisecond
# off, with a checker that accepts text after the answer.
TASKS: dict[str, dict] = {
    "ab": {"length": 5},
    "base_conversion": {},
    "basic_arithmetic": {},
    "binary_alternation": {"min_n": 6, "max_n": 12},
    "calendar_arithmetic": {},
    "chain_sum": {"min_terms": 6, "max_terms": 10},
    "count_bits": {"max_n": 65535},
    "course_schedule": {},
    "decimal_chain_sum": {},
    "largest_island": {},
    "letter_counting": {},
    "maze": {"min_dist": 3, "max_dist": 6, "min_grid_size": 5, "max_grid_size": 7},
    "rotten_oranges": {"min_n": 3, "max_n": 5},
    "spell_backward": {},
    "string_insertion": {"min_string_length": 5, "max_string_length": 12},
    "string_splitting": {},
}
# Task -> its budget in generated tokens: twice the median right reply of the release in the probe the task
# passed, rounded up to a multiple of 64. A right reply earns one less its tokens over this.
BUDGETS = {
    "ab": 1344,
    "base_conversion": 448,
    "basic_arithmetic": 384,
    "binary_alternation": 1536,
    "calendar_arithmetic": 256,
    "chain_sum": 256,
    "count_bits": 768,
    "course_schedule": 768,
    "decimal_chain_sum": 320,
    "largest_island": 576,
    "letter_counting": 448,
    "maze": 1024,
    "rotten_oranges": 1088,
    "spell_backward": 704,
    "string_insertion": 1344,
    "string_splitting": 1536,
}


# The tasks kept out of training, so that an adapter can be scored on tasks it never saw: every fourth, in the
# SHA-256 order of their names, of the 17 that passed a probe. The rule was applied once, before time_intervals
# was withdrawn, and is not applied again to the 16.
UNSEEN = ("spell_backward", "string_insertion", "binary_alternation", "base_conversion")


def require_gym():
    """Reasoning Gym at VERSION. Raises ImportError naming the install when it is absent, and RuntimeError on
    another version, since a task's items and checker can change between releases."""
    try:
        import reasoning_gym  # noqa: PLC0415  an optional dependency, absent from the Halo image
    except ImportError as error:
        raise ImportError(f"gym_tasks needs reasoning-gym=={VERSION}: pip install reasoning-gym=={VERSION}") from error
    if version("reasoning-gym") != VERSION:
        raise RuntimeError(
            f"reasoning-gym {version('reasoning-gym')} is installed; these items are pinned to {VERSION}"
        )
    return reasoning_gym


def entry_of(gym, task: str, seed: int, config: dict) -> tuple[object, dict]:
    """The library's dataset of one item of ``task`` at ``seed`` and that item: its question, answer and metadata."""
    data = gym.create_dataset(task, size=1, seed=seed, **config)
    return data, data[0]


def question_sha256(question: str) -> str:
    """The checksum an item keeps of its question, to tell when a task no longer gives that question."""
    return hashlib.sha256(question.encode()).hexdigest()


def build_items(split: str, per_task: int, tasks: dict[str, dict] | None = None) -> list[dict]:
    """``per_task`` items of every task in ``tasks`` (TASKS by default) from ``split``. An item names the task,
    seed and settings it came from and the checksum of its question, so that ``grade`` can draw it again. A
    question a task has already given in this build is passed over for its next seed. Raises on an unknown
    split and on a ``per_task`` that would run into the next split's seeds."""
    if split not in SPLITS:
        raise ValueError(f"no split named {split!r}; the splits are {SPLITS}")
    if not 0 < per_task <= 10_000:
        raise ValueError(f"a split holds 1 to 10,000 items of a task, not {per_task}")
    gym = require_gym()
    items = []
    for task, config in (TASKS if tasks is None else tasks).items():
        seen: set[str] = set()
        seed = SPLIT_SEEDS[split]
        while len(seen) < per_task:
            _, entry = entry_of(gym, task, seed, config)
            seed += 1
            if seed - SPLIT_SEEDS[split] > 50_000:
                raise ValueError(f"{task} gave fewer than {per_task} distinct questions in 50,000 seeds")
            if entry["question"] in seen:
                continue
            seen.add(entry["question"])
            item_id = f"{split}-gym-{task}-{len(seen) - 1:04d}"
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{entry['question']}\n\n{ANSWER_ONLY}"},
            ]
            source = {
                "task": task,
                "seed": seed - 1,
                "config": config,
                "question_sha256": question_sha256(entry["question"]),
            }
            items.append(
                {
                    "item_id": item_id,
                    "set_id": item_id,
                    "family": "gym",
                    "task": task,
                    "split": split,
                    "expected": str(entry["answer"]),
                    "source": source,
                    "messages": messages,
                }
            )
    return items


def grade(items: list[dict], replies: list[dict]) -> list[dict]:
    """One record per reply: its item, seed and task, and ``right``, which is True only when the reply ended
    normally and the task's own checker gives its text full marks. A checker's partial credit counts as wrong,
    and a failed request is None. Raises when an item drawn again differs from the one that was asked, on a
    reply to an unknown item and on two replies to one item and seed."""
    gym = require_gym()
    known = {item["item_id"]: item for item in items}
    drawn: dict[str, tuple[object, dict]] = {}
    seen: set[tuple[str, int]] = set()
    grades = []
    for reply in replies:
        key = (reply["item_id"], reply["seed"])
        if key[0] not in known:
            raise ValueError(f"a reply names {key[0]!r}, which the item file does not hold")
        if key in seen:
            raise ValueError(f"two replies for {key[0]!r} at seed {key[1]}")
        seen.add(key)
        item = known[key[0]]
        source = item["source"]
        if key[0] not in drawn:
            drawn[key[0]] = entry_of(gym, source["task"], source["seed"], source["config"])
            if question_sha256(drawn[key[0]][1]["question"]) != source["question_sha256"]:
                raise ValueError(f"{key[0]} drawn again is not the question that was asked")
        data, entry = drawn[key[0]]
        text = reply.get("response")
        if reply.get("error"):
            right = None
        elif not isinstance(text, str) or reply.get("finish_reason") != "stop":
            right = False
        else:
            right = data.score_answer(answer=text.strip(), entry=entry) == 1.0
        grades.append({"item_id": key[0], "seed": key[1], "task": item["task"], "right": right})
    return grades


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="write the items of one split")
    build.add_argument("--split", required=True, choices=SPLITS)
    build.add_argument("--per-task", type=int, required=True)
    build.add_argument("--tasks", help="a JSON file of task -> settings to draw from in place of TASKS")
    build.add_argument("--out", required=True)
    check = commands.add_parser("grade", help="grade replies with each task's own checker")
    check.add_argument("--items", required=True)
    check.add_argument("--replies", required=True)
    check.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.command == "build":
        records = build_items(a.split, a.per_task, json.loads(Path(a.tasks).read_text()) if a.tasks else None)
    else:
        records = grade(load(a.items), load(a.replies))
    blob = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    Path(a.out).write_text(blob)
    sys.stdout.write(f"{len(records)} rows -> {a.out}, sha256 {hashlib.sha256(blob.encode()).hexdigest()}\n")


if __name__ == "__main__":
    main()
