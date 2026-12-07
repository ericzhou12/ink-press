"""Items drawn from Reasoning Gym (Apache-2.0, arXiv 2505.24760): a fixed list of its tasks that are solved by
stepping through a process, generated at seeds that keep the three splits apart, and graded by its own checkers.

Reasoning Gym is not in the Halo image. Run where reasoning-gym==VERSION is installed:
  python -m competition.state_tracking.gym_tasks build --split train --per-task 6 --out items.jsonl
  python -m competition.state_tracking.gym_tasks grade --items items.jsonl --replies replies.jsonl --out grades.jsonl
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import operator
import sys
from fractions import Fraction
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
# Task -> the settings that differ from the library's defaults, for the tasks an adapter is trained on. They
# passed the screen of results/gym-probe-1 or, at the easier setting given here, of results/gym-probe-2, and
# then the audit of results/gym-audit: every key checked against a solver written from the question alone, no
# constant answer right on more than a quarter of the questions, and fewer than half the questions trivial.
TRAINING: dict[str, dict] = {
    "ab": {"length": 5},
    "basic_arithmetic": {},
    "chain_sum": {"min_terms": 6, "max_terms": 10},
    "count_bits": {"max_n": 65535},
    "decimal_chain_sum": {},
    "largest_island": {},
    "string_splitting": {},
}
# Tasks an adapter is scored on and never trained on. The first three are what is left of the four the probes'
# rule kept unseen; the last two passed a probe and were moved out of training because one constant answer is
# right on more than a quarter of their questions, which a reward for short replies would pay.
SCORED_ONLY: dict[str, dict] = {
    "spell_backward": {},
    "base_conversion": {},
    "binary_alternation": {"min_n": 6, "max_n": 12},
    "rotten_oranges": {"min_n": 3, "max_n": 5},
    "course_schedule": {},
}
TASKS = TRAINING | SCORED_ONLY
# Task -> its budget in generated tokens: twice the median right reply of the release in the probe the task
# passed, rounded up to a multiple of 64. A right reply earns one less its tokens over this.
BUDGETS = {
    "ab": 1344,
    "base_conversion": 448,
    "basic_arithmetic": 384,
    "binary_alternation": 1536,
    "chain_sum": 256,
    "count_bits": 768,
    "course_schedule": 768,
    "decimal_chain_sum": 320,
    "largest_island": 576,
    "rotten_oranges": 1088,
    "spell_backward": 704,
    "string_splitting": 1536,
}
EXACT = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def exact_value(node: ast.expr) -> Fraction:
    """The value of an arithmetic expression of integers, + - * / and brackets, with no rounding. Raises
    ValueError on anything else."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -exact_value(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in EXACT:
        return EXACT[type(node.op)](exact_value(node.left), exact_value(node.right))
    raise ValueError(f"not an arithmetic expression of integers: {ast.dump(node)}")


def usable(task: str, entry: dict) -> bool:
    """Whether the library's answer to ``entry`` can be trained and graded on. A basic_arithmetic key is checked
    against the exact value of its expression, since the library divides with rounding and about 1 in 100 of its
    divisions does not come out even. A base_conversion question with an empty key is the library's blank for
    the number zero."""
    if task == "basic_arithmetic":
        expression = entry["question"].strip().removeprefix("Calculate ").removesuffix(".")
        return exact_value(ast.parse(expression, mode="eval").body) == Fraction(entry["answer"])
    return bool(str(entry["answer"]))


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


def build_items(split: str, per_task: int, tasks: dict[str, dict] | None = None, skip: int = 0) -> list[dict]:
    """``per_task`` items of every task in ``tasks`` (TASKS by default) from ``split``, starting ``skip`` seeds
    into it so that a later draw can stay clear of an earlier one. An item's id names its task, a tag of its
    settings and its seed, and the item keeps the checksum of its question so that ``grade`` can draw it again. A
    question a task has already given in this build, or one that is not ``usable``, is passed over for its next
    seed. Raises on an unknown split and on a draw that would leave the split's seeds."""
    if split not in SPLITS:
        raise ValueError(f"no split named {split!r}; the splits are {SPLITS}")
    if not 0 < per_task <= 10_000 or not 0 <= skip <= 40_000:
        raise ValueError(
            f"a draw takes 1 to 10,000 items of a task from at most 40,000 seeds in, not {per_task} from {skip}"
        )
    gym = require_gym()
    items = []
    for task, config in (TASKS if tasks is None else tasks).items():
        seen: set[str] = set()
        seed = SPLIT_SEEDS[split] + skip
        tag = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:6]
        while len(seen) < per_task:
            _, entry = entry_of(gym, task, seed, config)
            seed += 1
            if seed - SPLIT_SEEDS[split] > 50_000:
                raise ValueError(
                    f"{task} gave fewer than {per_task} distinct questions before seed 50,000 of the split"
                )
            if entry["question"] in seen or not usable(task, entry):
                continue
            seen.add(entry["question"])
            item_id = f"{split}-gym-{task}-{tag}-{seed - 1}"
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
    build.add_argument("--skip", type=int, default=0, help="seeds to pass over at the start of the split")
    build.add_argument("--out", required=True)
    check = commands.add_parser("grade", help="grade replies with each task's own checker")
    check.add_argument("--items", required=True)
    check.add_argument("--replies", required=True)
    check.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.command == "build":
        records = build_items(a.split, a.per_task, json.loads(Path(a.tasks).read_text()) if a.tasks else None, a.skip)
    else:
        records = grade(load(a.items), load(a.replies))
    blob = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    Path(a.out).write_text(blob)
    sys.stdout.write(f"{len(records)} rows -> {a.out}, sha256 {hashlib.sha256(blob.encode()).hexdigest()}\n")


if __name__ == "__main__":
    main()
