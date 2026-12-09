"""Compare two collections of replies to the pinned Reasoning Gym questions: right answers, generated tokens and
the paired difference in tokens, with the interval and the guard that GYM-SFT-1 and REWARD-TRANSFER-1 fixed."""

from pathlib import Path
from random import Random
from statistics import mean

from .readout import load

CONTROLS = ("course_schedule", "rotten_oranges")  # one constant answer is often right: read apart
HEAVY = ("binary_alternation", "string_splitting")  # the two tasks that held most of the first saving
FEWER_RIGHT_ALLOWED = 2


def interval(changes: list[float]) -> list[float]:
    """2,000 means of the paired differences redrawn with replacement by Random(0), and of those sorted means
    the ones at zero-based indices 50 and 1949."""
    rng = Random(0)
    means = sorted(mean(rng.choices(changes, k=len(changes))) for _ in range(2000))
    return [means[50], means[1949]]


def arm(grades: Path, replies: Path) -> dict[str, dict]:
    """By question: whether the reply was graded right, its generated tokens and whether it was cut off."""
    right = {row["item_id"]: row["right"] for row in load(grades)}
    return {
        row["item_id"]: {
            "right": right[row["item_id"]],
            "tokens": row["completion_tokens"],
            "cut_off": row["finish_reason"] == "length",
        }
        for row in load(replies)
    }


def describe(ids: list[str], first: dict, second: dict, names: tuple[str, str]) -> dict:
    """The two arms on ``ids``, with every difference the first less the second and keys that carry ``names``."""
    a, b = names
    changes = [first[i]["tokens"] - second[i]["tokens"] for i in ids]
    both = [first[i]["tokens"] - second[i]["tokens"] for i in ids if first[i]["right"] and second[i]["right"]]
    only_first = [i for i in ids if first[i]["right"] and not second[i]["right"]]
    only_second = [i for i in ids if second[i]["right"] and not first[i]["right"]]
    return {
        "questions": len(ids),
        f"{a}_right": sum(first[i]["right"] for i in ids),
        f"{b}_right": sum(second[i]["right"] for i in ids),
        f"{a}_cut_off": sum(first[i]["cut_off"] for i in ids),
        f"{b}_cut_off": sum(second[i]["cut_off"] for i in ids),
        f"{a}_tokens": mean(first[i]["tokens"] for i in ids),
        f"{b}_tokens": mean(second[i]["tokens"] for i in ids),
        "token_difference": mean(changes),
        "token_difference_interval": interval(changes),
        f"only_{a}_right": len(only_first),
        f"only_{a}_right_where_{b}_was_cut_off": sum(second[i]["cut_off"] for i in only_first),
        f"only_{b}_right": len(only_second),
        f"only_{b}_right_where_{a}_was_cut_off": sum(first[i]["cut_off"] for i in only_second),
        "both_right": len(both),
        "token_difference_both_right": mean(both) if both else None,
        f"{a}_shorter_on": sum(change < 0 for change in changes),
    }


def side_by_side(ids: list[str], arms: dict[str, dict]) -> dict:
    """Several arms on ``ids``: for each, how many replies are right, were cut off or stopped normally with a
    wrong answer, and its mean generated tokens over all of them; then the questions every arm has right, with
    each arm's mean tokens on those."""
    shared = [i for i in ids if all(replies[i]["right"] for replies in arms.values())]
    return {
        "questions": len(ids),
        "arms": {
            name: {
                "right": sum(replies[i]["right"] for i in ids),
                "cut_off": sum(replies[i]["cut_off"] for i in ids),
                "wrong_after_a_normal_stop": sum(not replies[i]["right"] and not replies[i]["cut_off"] for i in ids),
                "mean_tokens": mean(replies[i]["tokens"] for i in ids),
            }
            for name, replies in arms.items()
        },
        "right_in_every_arm": len(shared),
        "mean_tokens_where_every_arm_is_right": {
            name: mean(replies[i]["tokens"] for i in shared) if shared else None for name, replies in arms.items()
        },
    }


def compare(task: dict[str, str], first: dict, second: dict, names: tuple[str, str]) -> dict:
    """The readout of two arms over the questions of ``task``: the 100 primary ones with the registered test
    (the interval's upper end below zero and at most FEWER_RIGHT_ALLOWED fewer right for the first arm), the
    primary ones without the HEAVY tasks, the 20 CONTROLS and every task. Raises ValueError when an arm does not
    hold one graded reply for each question."""
    grades = [reply["right"] for replies in (first, second) for reply in replies.values()]
    if set(first) != set(task) or set(second) != set(task) or None in grades:
        raise ValueError("An arm does not hold one graded reply for each question")
    ids = sorted(task)
    primary_ids = [i for i in ids if task[i] not in CONTROLS]
    primary = describe(primary_ids, first, second, names)
    primary["accuracy_guard_met"] = primary[f"{names[0]}_right"] >= primary[f"{names[1]}_right"] - FEWER_RIGHT_ALLOWED
    primary["passed"] = primary["token_difference_interval"][1] < 0 and primary["accuracy_guard_met"]
    return {
        "primary_100": primary,
        "without_the_two_heavy_tasks": describe(
            [i for i in primary_ids if task[i] not in HEAVY], first, second, names
        ),
        "controls_20": describe([i for i in ids if task[i] in CONTROLS], first, second, names),
        "by_task": {
            name: describe([i for i in ids if task[i] == name], first, second, names)
            for name in sorted(set(task.values()))
        },
    }
