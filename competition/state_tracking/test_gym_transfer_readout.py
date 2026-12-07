"""Recount the frozen GYM-TRANSFER-1 grades against the blind archive without loading any answer key."""

import json
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

from .gym_tasks import TRAINING
from .gym_transfer_audit import audit, read_object
from .gym_transfer_worker import unique_object

ROOT = Path(__file__).parent / "results" / "gym-transfer-1"
REVISION = "a03d85e464e214ef3466ec88c58b272d172df1f6"
SEPARATE = {"rotten_oranges", "course_schedule"}
UNSEEN = {"spell_backward", "base_conversion", "binary_alternation"}
PRIMARY = TRAINING.keys() | UNSEEN


def records(path):
    return [json.loads(line, object_pairs_hook=unique_object) for line in path.read_bytes().splitlines()]


def paired_grades():
    arms = []
    for arm in ("release", "grpo"):
        raw = records(ROOT / "raw" / arm / "replies.jsonl")
        grades = records(ROOT / f"grades_{arm}.jsonl")
        assert Counter(g["task"] for g in grades) == dict.fromkeys(PRIMARY | SEPARATE, 10)
        side = {}
        for row, grade in zip(raw, grades, strict=True):
            uid = row["item_id"]
            assert uid == grade["item_id"] and uid.startswith(f"dev-gym-{grade['task']}-") and uid not in side
            assert grade["seed"] == row["seed"] == 0 and type(grade["right"]) is bool
            assert not grade["right"] or row["finish_reason"] == "stop"
            side[uid] = (grade["task"], grade["right"], row["completion_tokens"], row["finish_reason"] == "length")
        arms.append(side)
    release, adapter = arms
    assert release.keys() == adapter.keys()
    pairs = []
    for uid in sorted(release):
        task, left, before, cut_left = release[uid]
        other, right, after, cut_right = adapter[uid]
        assert task == other
        pairs.append((task, left, right, before, after, cut_left, cut_right))
    return pairs


def interval(differences):
    rng = Random(0)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(2000))
    return [means[50], means[1949]]


def recount(pairs, tasks, *, detailed=True):
    rows = [p for p in pairs if p[0] in tasks]
    _, left, right, before, after, cut_left, cut_right = zip(*rows, strict=True)
    changes = [b - a for a, b in zip(before, after, strict=True)]
    result = {
        "questions": len(rows),
        "release_right": sum(left),
        "adapter_right": sum(right),
        "release_tokens": mean(before),
        "adapter_tokens": mean(after),
        "token_difference": mean(changes),
        "token_difference_interval": interval(changes),
    }
    if detailed:
        shared = [b - a for _, x, y, a, b, _, _ in rows if x and y]
        result.update(
            only_release_right=sum(left) - len(shared),
            only_adapter_right=sum(right) - len(shared),
            release_cut_off=sum(cut_left),
            adapter_cut_off=sum(cut_right),
            both_right=len(shared),
            token_difference_both_right=mean(shared),
            token_difference_both_right_interval=interval(shared),
            adapter_shorter_on=sum(d < 0 for d in changes),
        )
    return result


def test_all_registered_readouts_from_exported_grades():
    report = read_object(ROOT / "readout.json")
    raw = audit(ROOT / "raw", REVISION)
    assert raw["replies_sha256"] == report["checks_before_grading"]["replies_sha256"]
    pairs = paired_grades()
    main = recount(pairs, PRIMARY)
    main["relative_token_saving"] = 1 - main["adapter_tokens"] / main["release_tokens"]
    assert main == report["primary_100"]
    assert recount(pairs, SEPARATE) == report["apart_20"]
    assert recount(pairs, UNSEEN, detailed=False) == report["the_three_the_probes_kept_unseen"]
    assert recount(pairs, TRAINING, detailed=False) == report["the_seven_audited_for_training"]
    assert {t: recount(pairs, {t}) for t in PRIMARY | SEPARATE} == report["by_task"]
    omitted = {}
    for task in PRIMARY:
        rest = recount(pairs, PRIMARY - {task}, detailed=False)
        omitted[task] = {"token_difference": rest["token_difference"], "interval": rest["token_difference_interval"]}
    assert omitted == report["leave_one_task_out"]
    saving = main["token_difference_interval"][1] < 0
    guard = main["adapter_right"] >= main["release_right"] - 2
    assert report["rule"] == {
        "interval_entirely_below_zero": saving,
        "at_most_two_fewer_right": guard,
        "saving_on_unseen_tasks": saving and guard,
    }


def test_exploratory_cutoff_and_task_breakdown():
    rows = [p for p in paired_grades() if p[0] in PRIMARY]
    assert Counter((x, y, c, d, b < a) for _, x, y, a, b, c, d in rows if x != y) == {
        (False, True, True, False, True): 3,
        (True, False, False, False, True): 3,
    }
    assert sum(a - b for t, _, _, a, b, _, _ in rows if t == "string_splitting") == 5446
    assert sum(a - b for _, _, _, a, b, _, _ in rows) == 11682
    complete = [p for p in rows if not p[5] and not p[6]]
    assert (len(complete), sum(p[1] for p in complete), sum(p[2] for p in complete)) == (95, 95, 92)
    shared = [p for p in rows if p[1] and p[2]]
    assert round(100 * (1 - sum(p[4] for p in shared) / sum(p[3] for p in shared)), 2) == 22.86
