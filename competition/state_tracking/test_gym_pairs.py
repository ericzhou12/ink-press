"""The paired comparison of two collections on the Reasoning Gym questions: its interval, its counts and the
registered test."""

from random import Random
from statistics import mean

import pytest

from .gym_pairs import CONTROLS, HEAVY, compare, describe, interval, side_by_side

TASKS = ("ab", "chain_sum", "count_bits", "binary_alternation", "string_splitting", *CONTROLS)


def arms(first_wrong: int = 0, second_wrong: int = 0, saving: int = 50) -> tuple[dict, dict, dict]:
    """A roster of 100 primary questions and 20 controls, and two arms on it: the first ``saving`` tokens shorter
    on every question, each wrong on its first questions in id order."""
    primary = [task for task in TASKS if task not in CONTROLS]
    task = {f"q{i:03d}": primary[i % len(primary)] for i in range(100)}
    task |= {f"z{i:03d}": CONTROLS[i % 2] for i in range(20)}
    ids = sorted(task)
    first = {i: {"right": n >= first_wrong, "tokens": 300 - saving, "cut_off": False} for n, i in enumerate(ids)}
    second = {i: {"right": n >= second_wrong, "tokens": 300, "cut_off": n < second_wrong} for n, i in enumerate(ids)}
    return task, first, second


def test_the_interval_is_the_registered_resampling():
    changes = [float(n % 7 - 3) for n in range(100)]
    rng = Random(0)
    means = sorted(mean(rng.choices(changes, k=100)) for _ in range(2000))
    assert interval(changes) == [means[50], means[1949]] and interval([-5.0] * 40) == [-5.0, -5.0]
    low, high = interval(changes)
    assert low < mean(changes) < high


def test_an_arm_is_described_by_its_counts_and_the_paired_difference():
    task, first, second = arms(first_wrong=1, second_wrong=3)
    ids = sorted(i for i in task if task[i] not in CONTROLS)
    report = describe(ids, first, second, ("rl", "sft"))
    assert (report["questions"], report["rl_right"], report["sft_right"]) == (100, 99, 97)
    assert (report["rl_cut_off"], report["sft_cut_off"]) == (0, 3)
    assert (report["only_rl_right"], report["only_rl_right_where_sft_was_cut_off"]) == (2, 2)
    assert (report["only_sft_right"], report["only_sft_right_where_rl_was_cut_off"]) == (0, 0)
    assert report["both_right"] == 97 and report["rl_shorter_on"] == 100
    assert report["token_difference"] == -50 and report["token_difference_interval"] == [-50, -50]
    assert report["rl_tokens"] == 250 and report["token_difference_both_right"] == -50


def test_the_registered_test_needs_a_saving_and_at_most_two_fewer_right():
    assert compare(*arms(first_wrong=2), ("a", "b"))["primary_100"]["passed"], "two fewer right is allowed"
    three = compare(*arms(first_wrong=3), ("a", "b"))["primary_100"]
    assert (three["accuracy_guard_met"], three["passed"]) == (False, False), "three fewer right is not"
    longer = compare(*arms(saving=-50), ("a", "b"))["primary_100"]
    assert (longer["accuracy_guard_met"], longer["passed"]) == (True, False), "no saving, no pass"
    report = compare(*arms(), ("a", "b"))
    assert report["primary_100"]["questions"] == 100 and report["controls_20"]["questions"] == 20
    assert report["without_the_two_heavy_tasks"]["questions"] == 100 - 20 * len(HEAVY)
    assert set(report["by_task"]) == set(TASKS) and "passed" not in report["controls_20"]
    task, first, second = arms()
    first["q000"]["right"] = None
    with pytest.raises(ValueError, match="one graded reply"):
        compare(task, first, second, ("a", "b"))
    del second["z001"]
    first["q000"]["right"] = True
    with pytest.raises(ValueError, match="one graded reply"):
        compare(task, first, second, ("a", "b"))


def test_several_arms_are_set_side_by_side_with_their_shared_successes():
    ids = [f"q{i}" for i in range(10)]
    arms = {
        "release": {i: {"right": n != 0, "tokens": 400, "cut_off": n == 0} for n, i in enumerate(ids)},
        "seed0": {i: {"right": n != 1, "tokens": 200 + 10 * n, "cut_off": False} for n, i in enumerate(ids)},
        "seed3": {i: {"right": True, "tokens": 300, "cut_off": False} for i in ids},
    }
    report = side_by_side(ids, arms)
    assert report["questions"] == 10 and report["right_in_every_arm"] == 8
    assert report["arms"]["release"] == {"right": 9, "cut_off": 1, "wrong_after_a_normal_stop": 0, "mean_tokens": 400}
    assert report["arms"]["seed0"]["wrong_after_a_normal_stop"] == 1 and report["arms"]["seed0"]["cut_off"] == 0
    assert report["mean_tokens_where_every_arm_is_right"]["seed0"] == mean(200 + 10 * n for n in range(2, 10))
    none = side_by_side(ids[:2], arms)
    assert none["right_in_every_arm"] == 0 and none["mean_tokens_where_every_arm_is_right"]["seed3"] is None
