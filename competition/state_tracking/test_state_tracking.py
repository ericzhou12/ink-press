"""Checks of the bin machine and of the items built on it (standard library only)."""

from __future__ import annotations

import json

import pytest

from .budgets import (
    CAPS,
    SPREAD_NEEDED,
    by_budget,
    caps_for,
    credit,
    paired_credit_difference,
    spread_of_right_replies,
)
from .compare import require_comparable, roster_of
from .evaluate import build_report, dump, parse_effort
from .evaluate import main as evaluate_main
from .generator import (
    CHAIN_LENGTHS,
    DEPTHS,
    LENGTH,
    N_BINS,
    POOLS,
    ROUTING,
    SPLITS,
    TEMPLATES,
    depths_at,
    generate,
    generate_chains,
)
from .machine import OPERATIONS, depends_on, run
from .pool import (
    REWARDS,
    SEEDS_PER_SOURCE,
    assistant_message,
    complete_replies,
    grpo_rows,
    merge_sources,
    provenance,
    require_roster,
    source_counts,
    split_by_set,
    supervised_rows,
)
from .prompt_baseline import DRAFT_INSTRUCTION, with_draft_instruction, without_draft_instruction
from .readout import by_depth, by_length, grade, is_right, paired_gap, verdict
from .reply_labels import IGNORED, whole_reply_labels
from .traces import scripted_rows, scripted_trace

DEV = generate("dev", 40, seed=0)


def op(kind: str, *bins: str, amount: int | None = None) -> dict:
    return {"kind": kind, "bins": list(bins)} | ({} if amount is None else {"amount": amount})


def test_the_machine_applies_each_operation_and_refuses_a_bad_list():
    start = {"a": 10, "b": 3, "c": 0}
    steps = [
        op("add", "a", amount=5),  # a 15
        op("remove", "b", amount=2),  # b 1
        op("double", "a"),  # a 30
        op("move", "a", "c", amount=7),  # a 23, c 7
        op("copy", "b", "c"),  # b 7
        op("swap", "a", "b"),  # a 7, b 23
    ]
    assert run(start, steps) == {"a": 7, "b": 23, "c": 7}
    assert start == {"a": 10, "b": 3, "c": 0}, "the start is left as it was"
    with pytest.raises(ValueError, match="below zero"):
        run(start, [op("remove", "b", amount=4)])
    assert run(start, [op("remove", "b", amount=4)], allow_negative=True)["b"] == -1
    for bad in (op("halve", "a"), op("add", "z", amount=1), op("swap", "a", "a"), op("move", "a", amount=1)):
        with pytest.raises(ValueError):
            run(start, [bad])
    assert set(OPERATIONS) == {"add", "remove", "double", "move", "copy", "swap"}


def test_the_slice_follows_a_count_through_copies_and_swaps():
    steps = [
        op("add", "a", amount=4),  # 0: lost when a is overwritten at 2
        op("add", "b", amount=6),  # 1: feeds a through the copy
        op("copy", "a", "b"),  # 2
        op("double", "c"),  # 3: c never reaches a
        op("swap", "a", "c"),  # 4: the asked bin now holds what c held
        op("move", "b", "a", amount=2),  # 5: adds a fixed 2 to a, whatever b holds
    ]
    assert depends_on(steps, "a") == [3, 4, 5]
    assert depends_on(steps, "c") == [1, 2, 4]
    assert depends_on(steps, "b") == [1, 5]
    assert depends_on([], "a") == []


def test_an_items_answer_needs_exactly_the_operations_of_its_depth():
    for item in DEV:
        start, steps, query = item["program"]["start"], item["program"]["operations"], item["query"]
        needed = depends_on(steps, query)
        assert len(steps) == LENGTH == item["length"] and len(needed) == item["depth"]
        assert str(run(start, steps)[query]) == item["expected"] and 10 <= int(item["expected"]) <= 99
        only_needed = [steps[i] for i in needed]
        assert run(start, only_needed, allow_negative=True)[query] == int(item["expected"]), item["item_id"]
        assert any(steps[i]["kind"] in ROUTING for i in needed), item["item_id"]


def test_a_set_keeps_its_start_and_its_operations_and_varies_only_the_bins():
    sets: dict[str, list[dict]] = {}
    for item in DEV:
        sets.setdefault(item["set_id"], []).append(item)
    assert len(sets) == 40
    for members in sets.values():
        assert tuple(item["depth"] for item in members) == DEPTHS
        shapes = {tuple((o["kind"], o.get("amount")) for o in item["program"]["operations"]) for item in members}
        starts = {tuple(item["program"]["start"].items()) for item in members}
        assert len(shapes) == 1 and len(starts) == 1 and len({item["query"] for item in members}) == 1
        assert len({len(item["expected"]) for item in members}) == 1
        assert len({item["messages"][1]["content"] for item in members}) == len(DEPTHS)


def test_splits_share_no_bin_name_and_no_sentence_and_a_seed_fixes_the_items():
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not set(POOLS[a]) & set(POOLS[b])
                assert not set(TEMPLATES[a].values()) & set(TEMPLATES[b].values())
        assert set(TEMPLATES[a]) == set(OPERATIONS) | {"start", "count", "ask"}
    assert generate("dev", 40, seed=0) == DEV and generate("dev", 3, seed=1) != DEV[: 3 * len(DEPTHS)]
    item = DEV[0]
    assert [m["role"] for m in item["messages"]] == ["system", "user"]
    assert item["item_id"] == "dev-bins-0000::depth-1" and len({i["item_id"] for i in DEV}) == len(DEV)
    assert all(f"{n}. " in item["messages"][1]["content"] for n in range(1, LENGTH + 1))
    with pytest.raises(ValueError):
        generate("test", 1, seed=0)


def test_lazy_readings_score_under_a_third_and_a_sets_prompts_are_equally_long():
    """Answering with the asked bin's starting count, or applying only the lines that name it, is right on fewer
    than a third of the items at each depth, and so is skipping the arithmetic past depth 1."""

    def named_lines_only(item: dict) -> int:
        query, count = item["query"], item["program"]["start"][item["query"]]
        for step in item["program"]["operations"]:
            if query not in step["bins"]:
                continue
            if step["kind"] == "add":
                count += step["amount"]
            elif step["kind"] == "remove":
                count -= step["amount"]
            elif step["kind"] == "double":
                count *= 2
            elif step["kind"] == "move":
                count += step["amount"] if step["bins"][1] == query else -step["amount"]
        return count

    def source_bin_start(item: dict) -> int:
        """Follow the swaps and copies back to the bin the answer comes from and give its starting count."""
        source = item["query"]
        for step in reversed(item["program"]["operations"]):
            first, second = (*step["bins"], None)[:2]
            if step["kind"] == "copy" and first == source:
                source = second
            elif step["kind"] == "swap" and source in (first, second):
                source = second if source == first else first
        return item["program"]["start"][source]

    items = generate("dev", 150, seed=0)
    for depth in DEPTHS:
        at_depth = [item for item in items if item["depth"] == depth]
        starting = sum(str(item["program"]["start"][item["query"]]) == item["expected"] for item in at_depth)
        named = sum(str(named_lines_only(item)) == item["expected"] for item in at_depth)
        redirected = sum(str(source_bin_start(item)) == item["expected"] for item in at_depth)
        assert starting / len(at_depth) < 1 / 3 and named / len(at_depth) < 1 / 3, (depth, starting, named)
        # At depth 1 the redirection is the whole task; past it, skipping the arithmetic has to fail.
        assert redirected == len(at_depth) if depth == 1 else redirected / len(at_depth) < 1 / 3, (depth, redirected)
    sets = {}
    for item in items:
        sets.setdefault(item["set_id"], set()).add(len(item["messages"][1]["content"].split()))
    assert all(len(lengths) == 1 for lengths in sets.values()), "the prompts of a set have the same number of words"


def answered(item: dict, text: str | None, seed: int = 0, **more) -> dict:
    return {"item_id": item["item_id"], "seed": seed, "response": text, "error": None, "finish_reason": "stop"} | more


def test_a_reply_is_right_only_as_the_bare_number_and_a_failed_request_is_not_graded():
    item = DEV[0]
    assert is_right(item, answered(item, item["expected"])) is True
    assert is_right(item, answered(item, f" {item['expected']}\n")) is True
    assert is_right(item, answered(item, f"The bin holds {item['expected']}.")) is False
    assert is_right(item, answered(item, str(int(item["expected"]) + 1))) is False
    assert is_right(item, answered(item, None)) is False
    assert is_right(item, answered(item, item["expected"], finish_reason="length")) is False
    assert is_right(item, answered(item, item["expected"], finish_reason=None)) is False, "an unknown ending"
    assert is_right(item, answered(item, None, error="HTTP 500")) is None


def test_the_readout_counts_by_depth_and_applies_the_rule_for_going_on():
    items = DEV[: 4 * len(DEPTHS)]
    wrong = lambda item: str(int(item["expected"]) + 1)  # noqa: E731
    direct = [answered(i, i["expected"] if i["depth"] <= 2 else wrong(i), completion_tokens=3) for i in items]
    reasoned = [answered(i, i["expected"] if i["depth"] <= 8 else wrong(i), completion_tokens=200) for i in items]
    sampled = []
    for i in items:
        for seed in range(4):
            right = i["depth"] in (4, 6) and seed == 0 or i["depth"] <= 2
            sampled.append(answered(i, i["expected"] if right else wrong(i), seed))
    sampled[0] = sampled[0] | {"response": None, "error": "timeout"}

    d, r, s = by_depth(items, direct), by_depth(items, reasoned), by_depth(items, sampled)
    assert [d[depth]["right"] for depth in DEPTHS] == [1, 1, 0, 0, 0, 0]
    assert [r[depth]["right"] for depth in DEPTHS] == [1, 1, 1, 1, 1, 0]
    assert d[4] == {
        "items": 4,
        "graded": 4,
        "failed": 0,
        "right": 0,
        "mean_output_tokens": 3,
        "sampled_items": 0,
        "mixed_items": 0,
    }
    assert s[1]["failed"] == 1 and s[1]["graded"] == 15 and s[1]["sampled_items"] == 4 and s[1]["mixed_items"] == 0
    assert [s[depth]["mixed_items"] for depth in DEPTHS] == [0, 0, 4, 4, 0, 0]

    rule = verdict(items, direct, reasoned, sampled)
    gaps = rule["paired_gap_by_depth"]
    assert {depth: gaps[depth]["gap"] for depth in DEPTHS} == {1: 0, 2: 0, 4: 1, 6: 1, 8: 1, 10: 0}
    assert gaps[4] == {"direct_graded": 4, "reasoned_graded": 4, "both_graded": 4, "gap": 1, "interval": [1, 1]}
    assert rule["gap_at_two_adjacent_depths"] and rule["mixed_items"] == 8 and rule["mixed_share"] == 8 / 24
    assert rule["unsampled_items"] == 0 and rule["enough_mixed"]
    low, high = rule["mixed_share_interval"]
    assert 0 <= low <= 8 / 24 <= high <= 1
    one_depth_only = [answered(i, i["expected"] if i["depth"] in (1, 2, 6) else wrong(i)) for i in items]
    lone = verdict(items, direct, one_depth_only, sampled)
    assert not lone["gap_at_two_adjacent_depths"], "a gap at one depth alone is not enough"
    unsampled = verdict(items, direct, reasoned, direct)
    assert unsampled["unsampled_items"] == len(items) and unsampled["mixed_share"] == 0
    assert not unsampled["enough_mixed"], "an item with one sample is not mixed"
    with pytest.raises(ValueError, match="does not hold"):
        by_depth(items, [answered(DEV[-1], "10")])
    with pytest.raises(ValueError, match="two replies"):
        grade(items, [answered(items[0], "10"), answered(items[0], "11")])


def test_the_gap_is_read_only_on_pairs_both_collections_graded():
    """Two collections that answer alike show no gap, even when one of them lost its requests on exactly the
    items it would have got right."""
    items = [item for item in DEV[: 4 * len(DEPTHS)] if item["depth"] == 4]
    right_on = {items[0]["item_id"], items[1]["item_id"]}
    alike = lambda i, seed: answered(i, i["expected"] if i["item_id"] in right_on else "0", seed)  # noqa: E731
    reasoned = [alike(i, 0) for i in items]
    direct = [
        alike(i, 0) | ({"response": None, "error": "HTTP 500"} if i["item_id"] in right_on else {}) for i in items
    ]
    unpaired = by_depth(items, reasoned)[4]["right"] - by_depth(items, direct)[4]["right"]
    paired = paired_gap(items, direct, reasoned)[4]
    assert unpaired == 0.5 and paired["gap"] == 0
    assert (paired["direct_graded"], paired["reasoned_graded"], paired["both_graded"]) == (2, 4, 2)
    other_seed = paired_gap(items, [alike(i, 1) for i in items], reasoned)[4]
    assert other_seed["both_graded"] == 0 and other_seed["gap"] is None and other_seed["interval"] is None


def test_larger_items_scale_the_list_the_bins_and_the_depths():
    assert depths_at(LENGTH) == DEPTHS and depths_at(4 * LENGTH) == tuple(4 * depth for depth in DEPTHS)
    for bad in (LENGTH - 1, LENGTH + 1, 0):
        with pytest.raises(ValueError, match="multiple"):
            depths_at(bad)
    with pytest.raises(ValueError, match="bins"):
        generate("dev", 1, seed=0, n_bins=2)
    with pytest.raises(ValueError, match="bins"):
        generate("dev", 1, seed=0, n_bins=len(POOLS["dev"]) + 1)
    large = generate("dev", 6, seed=0, length=4 * LENGTH, n_bins=2 * N_BINS)
    assert [item["depth"] for item in large[: len(DEPTHS)]] == list(depths_at(4 * LENGTH))
    assert large[0]["item_id"] == f"dev-bins-{4 * LENGTH}x{2 * N_BINS}-0000::depth-{4 * DEPTHS[0]}"
    assert not {item["item_id"] for item in large} & {item["item_id"] for item in DEV}
    for item in large:
        start, steps, query = item["program"]["start"], item["program"]["operations"], item["query"]
        needed = depends_on(steps, query)
        assert len(start) == 2 * N_BINS and len(steps) == 4 * LENGTH == item["length"]
        assert len(needed) == item["depth"] and any(steps[i]["kind"] in ROUTING for i in needed)
        assert str(run(start, steps)[query]) == item["expected"] and 10 <= int(item["expected"]) <= 99
        assert run(start, [steps[i] for i in needed], allow_negative=True)[query] == int(item["expected"])
    shapes = {tuple((o["kind"], o.get("amount")) for o in item["program"]["operations"]) for item in large[:6]}
    assert len(shapes) == 1, "a set of the larger size keeps its operations too"


def test_a_chain_item_depends_on_every_one_of_its_operations():
    assert (*DEPTHS, LENGTH) == CHAIN_LENGTHS
    chains = generate_chains("dev", 20, seed=0)
    assert chains == generate_chains("dev", 20, seed=0) != generate_chains("dev", 20, seed=1)
    assert len({item["item_id"] for item in chains} | {item["item_id"] for item in DEV}) == len(chains) + len(DEV)
    assert chains[0]["item_id"] == "dev-chain-0000::length-1"
    for first in range(0, len(chains), len(CHAIN_LENGTHS)):
        members = chains[first : first + len(CHAIN_LENGTHS)]
        assert tuple(item["length"] for item in members) == CHAIN_LENGTHS and len({i["set_id"] for i in members}) == 1
        assert len({tuple(item["program"]["start"].items()) for item in members}) == 1
        longest = [(o["kind"], o.get("amount")) for o in members[-1]["program"]["operations"]]
        for item in members:
            start, steps, query = item["program"]["start"], item["program"]["operations"], item["query"]
            assert len(steps) == item["length"] == item["depth"] and len(start) == N_BINS
            assert depends_on(steps, query) == list(range(len(steps))), item["item_id"]
            assert steps[0]["kind"] in ROUTING, "the shortest chain already holds a swap or a copy"
            assert [(o["kind"], o.get("amount")) for o in steps] == longest[: len(steps)]
            assert str(run(start, steps)[query]) == item["expected"] and 10 <= int(item["expected"]) <= 99
            assert f"{len(steps)}. " in item["messages"][1]["content"]
            assert f"{len(steps) + 1}. " not in item["messages"][1]["content"]
    with pytest.raises(ValueError):
        generate_chains("test", 1, seed=0)
    members = chains[: len(CHAIN_LENGTHS)]
    replies = [
        answered(i, i["expected"] if seed == 0 or i["length"] == 1 else "0", seed) for i in members for seed in (0, 1)
    ]
    read = by_depth(members, replies)
    assert tuple(read) == CHAIN_LENGTHS, "a depth outside DEPTHS is read too"
    assert read[1]["right"] == 1 and read[1]["mixed_items"] == 0 and read[LENGTH] == read[2] | {"items": 1}
    assert read[LENGTH]["right"] == 0.5 and read[LENGTH]["mixed_items"] == 1


def test_a_right_reply_earns_the_share_of_budgets_it_fits_in():
    assert tuple(sorted(CAPS)) == CAPS and len(set(CAPS)) == len(CAPS)
    item = DEV[0]
    large = generate("dev", 1, seed=0, length=2 * LENGTH)[0]
    assert caps_for(item) == CAPS and caps_for(large) == tuple(2 * cap for cap in CAPS)
    right = lambda i, tokens, seed=0: answered(i, i["expected"], seed, completion_tokens=tokens)  # noqa: E731
    top = CAPS[-1]
    assert credit(item, right(item, 0)) == 1 and credit(item, right(item, top // 4)) == 0.75
    assert credit(item, right(item, top)) == 0 and credit(item, right(item, top + 50)) == 0
    assert credit(large, right(large, top)) == 0.5, "a list twice as long has twice the budget"
    assert credit(item, answered(item, "0", completion_tokens=10)) == 0
    assert credit(item, right(item, 10) | {"finish_reason": "length"}) == 0
    assert credit(item, answered(item, None, error="HTTP 500")) is None
    with pytest.raises(ValueError, match="completion_tokens"):
        credit(item, answered(item, item["expected"]))


def test_the_budget_readout_and_the_spread_of_right_replies():
    item, other = DEV[0], DEV[len(DEPTHS)]
    items = [item, other]
    right = lambda i, tokens, seed: answered(i, i["expected"], seed, completion_tokens=tokens)  # noqa: E731
    top = CAPS[-1]
    replies = [
        right(item, CAPS[0], 0),
        right(item, 2 * CAPS[0], 1),
        right(item, top + 1, 2),  # right, and past every budget
        answered(item, "0", 3, completion_tokens=5),
        right(other, 200, 0),
        right(other, 200, 1),
        answered(other, None, 2, error="timeout"),
    ]
    report = by_budget(items, replies)
    assert report["graded"] == 6 and report["failed"] == 1 and report["right"] == 5 / 6 and report["cut_off"] == 0
    cut = by_budget(items, [right(item, 10, 0) | {"finish_reason": "length"}])
    assert cut["cut_off"] == 1 and cut["right"] == 0
    assert report["right_within_cap"][CAPS[0]] == 1 / 6 and report["right_within_cap"][CAPS[2]] == 4 / 6
    assert report["right_within_cap"][top] == 4 / 6
    credits = [1 - CAPS[0] / top, 1 - 2 * CAPS[0] / top, 0, 0, 1 - 200 / top, 1 - 200 / top]
    assert report["mean_credit"] == pytest.approx(sum(credits) / 6)
    low, high = report["mean_credit_interval"]
    assert low <= report["mean_credit"] <= high
    assert by_budget(items, [])["right"] is None and by_budget(items, [])["mean_credit"] is None

    spread = spread_of_right_replies(items, replies)
    gap_of_first = 1 - CAPS[0] / (2 * CAPS[0])  # the shortest of three right replies against their median
    assert gap_of_first >= SPREAD_NEEDED
    assert spread["items"] == 2 and spread["eligible_items"] == 2
    assert spread["items_with_two_credits"] == 1, "two right replies of one length earn one credit"
    assert spread["median_gap"] == gap_of_first / 2 and spread["wide_items"] == 1
    assert spread["qualifying_items"] == 1 and spread["qualifying_share_of_all"] == 0.5
    third = DEV[2 * len(DEPTHS)]
    with_unanswered = spread_of_right_replies([*items, third], replies)
    assert with_unanswered["items"] == 3 and with_unanswered["eligible_items"] == 2
    assert with_unanswered["qualifying_share_of_all"] == 1 / 3, "an item with no right reply counts against it"
    past_every_budget = [right(third, 11 * top // 10, 0), right(third, 17 * top // 10, 1)]
    unpaid = spread_of_right_replies([third], past_every_budget)
    assert unpaid["wide_items"] == 1 and unpaid["items_with_two_credits"] == 0
    assert unpaid["qualifying_items"] == 0, "two right replies that both earn nothing give RL no signal"
    alone = spread_of_right_replies(items, replies[:1])
    assert alone["eligible_items"] == 0 and alone["qualifying_items"] == 0 and alone["qualifying_share_of_all"] == 0
    assert alone["median_gap"] is None
    with pytest.raises(ValueError, match="two replies"):
        by_budget(items, [replies[0], replies[0]])


def test_the_share_right_is_read_by_list_length():
    large = generate("dev", 2, seed=0, length=2 * LENGTH)
    items = DEV[: len(DEPTHS)] + large
    replies = [answered(i, i["expected"], completion_tokens=LENGTH * 30) for i in DEV[: len(DEPTHS)]]
    replies += [
        answered(i, i["expected"] if n % 2 else "0", completion_tokens=2 * LENGTH * 10) for n, i in enumerate(large)
    ]
    replies[0] = replies[0] | {"response": None, "error": "timeout"}
    report = by_length(items, replies)
    assert list(report) == [LENGTH, 2 * LENGTH]
    assert report[LENGTH]["items"] == len(DEPTHS) and report[LENGTH]["failed"] == 1 and report[LENGTH]["right"] == 1
    assert report[LENGTH]["output_tokens_per_operation"] == 30
    assert report[2 * LENGTH]["graded"] == 12 and report[2 * LENGTH]["right"] == 0.5
    assert report[2 * LENGTH]["output_tokens_per_operation"] == 10
    low, high = report[2 * LENGTH]["right_interval"]
    assert low <= 0.5 <= high


def test_the_prompt_baseline_changes_the_system_message_and_nothing_else():
    items = DEV[:3]
    drafted = with_draft_instruction(items)
    for item, changed in zip(items, drafted, strict=True):
        assert changed["messages"][0] == {
            "role": "system",
            "content": f"{item['messages'][0]['content']} {DRAFT_INSTRUCTION}",
        }
        assert changed["messages"][1:] == item["messages"][1:]
        assert {key: value for key, value in changed.items() if key != "messages"} == {
            key: value for key, value in item.items() if key != "messages"
        }
    assert items[0]["messages"][0]["content"].count(DRAFT_INSTRUCTION) == 0, "the items passed in are left alone"
    assert is_right(items[0], answered(drafted[0], items[0]["expected"])), "a reply is graded against its item"
    with pytest.raises(ValueError, match="system"):
        with_draft_instruction([items[0] | {"messages": items[0]["messages"][1:]}])


def test_two_models_are_compared_on_the_pairs_both_answered():
    items = DEV[: 2 * len(DEPTHS)]
    top = CAPS[-1]
    reply = lambda i, tokens, seed: answered(i, i["expected"], seed, completion_tokens=tokens)  # noqa: E731
    long = [reply(i, top // 2, seed) for i in items for seed in (0, 1)]
    short = [reply(i, top // 4, seed) for i in items for seed in (0, 1)]
    paired = paired_credit_difference(items, long, short, [0, 1])
    assert paired == {
        "scheduled_pairs": 24,
        "first_missing": 0,
        "second_missing": 0,
        "both_graded": 24,
        "difference": 0.25,
        "interval": [0.25, 0.25],
        "bounds_with_missing": [0.25, 0.25],
    }
    assert paired_credit_difference(items, short, long, [0, 1])["difference"] == -0.25
    wrong = [answered(i, "0", seed, completion_tokens=5) for i in items for seed in (0, 1)]
    assert paired_credit_difference(items, long, wrong, [0, 1])["difference"] == -0.5, "a wrong reply earns 0"
    lost = [r | {"response": None, "error": "HTTP 500"} if r["seed"] == 1 else r for r in short]
    partly = paired_credit_difference(items, long, lost, [0, 1])
    assert (partly["first_missing"], partly["second_missing"], partly["both_graded"]) == (0, 12, 12)
    assert partly["difference"] == 0.25, "a lost request is no answer and does not move the difference"
    # each of the 12 lost replies could have earned 0 or 1 against the 0.5 its pair earned
    assert partly["bounds_with_missing"] == [(12 * 0.25 + 12 * -0.5) / 24, (12 * 0.25 + 12 * 0.5) / 24]
    unanswered = paired_credit_difference(items, long, [], [0, 1])
    assert unanswered["both_graded"] == 0 and unanswered["difference"] is None and unanswered["interval"] is None
    assert unanswered["bounds_with_missing"] == [-0.5, 0.5]
    with pytest.raises(ValueError, match="outside the scheduled seeds"):
        paired_credit_difference(items, long, [reply(i, 10, 5) for i in items], [0, 1])


def test_runs_are_compared_only_on_one_roster_and_one_set_of_settings(tmp_path):
    report = {
        "model": "m",
        "temperature": 0.7,
        "max_tokens": CAPS[-1],
        "extra_body": {"reasoning_effort": "minimal"},
        "seeds": [0, 1, 2],
        "adapter": None,
        "generated": {"roster_sha256": "a" * 64, "sha256": "a" * 64, "draft_sentence": False},
    }
    drafted = report | {"generated": {"roster_sha256": "a" * 64, "sha256": "b" * 64, "draft_sentence": True}}
    require_comparable(report, report | {"adapter": "checkpoints/e"})
    require_comparable(report, drafted)
    pinned = report | {"model_revision": "a" * 40}
    require_comparable(pinned, pinned | {"adapter": "checkpoints/e"})
    for other in (report, report | {"model_revision": None}, report | {"model_revision": "b" * 40}):
        with pytest.raises(ValueError, match="model_revision"):
            require_comparable(pinned, other)
        with pytest.raises(ValueError, match="model_revision"):
            require_comparable(other, pinned, effort_screen=True)
    for change in ({"seeds": [0]}, {"temperature": 0.0}, {"extra_body": {"reasoning_effort": "low"}}, {"model": "n"}):
        with pytest.raises(ValueError, match=next(iter(change))):
            require_comparable(report, report | change)
    lower = report | {"extra_body": {"reasoning_effort": 0.05}}
    require_comparable(report, lower, effort_screen=True)
    with pytest.raises(ValueError, match="adapter"):
        require_comparable(report, lower | {"adapter": "checkpoints/e"}, effort_screen=True)
    with pytest.raises(ValueError, match="draft_sentence"):
        require_comparable(report, drafted, effort_screen=True)
    trained = report | {"adapter": "checkpoints/e"}
    with pytest.raises(ValueError, match="extra_body"):
        require_comparable(lower, trained)
    require_comparable(lower, trained, untrained_first=True)
    with pytest.raises(ValueError, match="has to be the release"):
        require_comparable(trained, lower, untrained_first=True)
    with pytest.raises(ValueError, match="seeds"):
        require_comparable(lower, trained | {"seeds": [0]}, untrained_first=True)
    other_roster = report | {"generated": report["generated"] | {"roster_sha256": "c" * 64}}
    with pytest.raises(ValueError, match="roster_sha256"):
        require_comparable(report, other_roster)

    items = DEV[:2]
    for name, rows in (("plain", items), ("drafted", with_draft_instruction(items))):
        (tmp_path / name).mkdir()
        (tmp_path / name / "items.jsonl").write_text(dump(rows))
    assert roster_of(tmp_path / "plain") == roster_of(tmp_path / "drafted") == items


def test_the_evaluation_report_and_its_refusal_of_unregistered_items(tmp_path, monkeypatch):
    items = DEV[: len(DEPTHS)]
    top = CAPS[-1]
    replies = [
        answered(i, i["expected"], seed, completion_tokens=top // (2 + 2 * seed), seconds=1.0 + seed)
        for i in items
        for seed in (0, 1)
    ]
    replies[0] = replies[0] | {"response": None, "error": "timeout", "completion_tokens": None, "seconds": None}
    report = build_report(items, replies, [0, 1])
    assert report["graded"] == 11 and report["failed"] == 1 and report["right"] == 1
    assert report["mean_credit_by_seed"] == {0: 0.5, 1: 0.75}
    assert report["mean_completion_tokens"] == pytest.approx((5 * top // 2 + 6 * top // 4) / 11)
    assert report["mean_seconds"] == pytest.approx((5 * 1.0 + 6 * 2.0) / 11)

    def rejected_roster(label, *options):
        out = tmp_path / label
        argv = ["evaluate", "--split", "dev", "--n-sets", "1", "--out", str(out), "--expect-sha256", "0" * 64]
        monkeypatch.setattr("sys.argv", [*argv, *options])
        with pytest.raises(SystemExit, match="not the registered"):
            evaluate_main()
        assert not (out / "replies.jsonl").exists(), "it stopped before any model was loaded"
        return [json.loads(line) for line in (out / "items.jsonl").read_text().splitlines()]

    written = rejected_roster("ordinary")
    assert [row["item_id"] for row in written] == [item["item_id"] for item in generate("dev", 1, seed=0)]
    longer = rejected_roster("longer", "--length", str(2 * LENGTH))
    assert {item["length"] for item in longer} == {2 * LENGTH}, "a larger size is generated when asked for"
    draft = rejected_roster("draft", "--draft-sentence")
    assert DRAFT_INSTRUCTION in draft[0]["messages"][0]["content"]


@pytest.mark.parametrize("existing", ["items.jsonl", "replies.jsonl", "report.json"])
def test_evaluation_preserves_even_a_partial_run(existing, tmp_path, monkeypatch):
    saved = tmp_path / existing
    saved.write_bytes(b"first measurement")
    argv = ["evaluate", "--split", "dev", "--n-sets", "1", "--out", str(tmp_path), "--expect-sha256", "0" * 64]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="fresh --out"):
        evaluate_main()
    assert list(tmp_path.iterdir()) == [saved]
    assert saved.read_bytes() == b"first measurement"


def test_training_rows_hold_whole_replies_with_their_rewards():
    first, second, third = DEV[0], DEV[len(DEPTHS)], DEV[2 * len(DEPTHS)]
    items = [first, second, third]
    top = CAPS[-1]

    def said(item, text, seed, tokens, **more):
        return answered(item, text, seed, completion_tokens=tokens, reasoning=f"work {seed}") | more

    replies = [
        said(first, first["expected"], 1, top // 4),  # written out of seed order
        said(first, first["expected"], 0, top // 2),
        said(first, "0", 2, top // 8),
        said(first, first["expected"], 3, 5, finish_reason="length"),
        said(first, "  ", 4, 5),
        said(first, None, 5, None, error="timeout"),
        said(second, "0", 0, 9),
        said(third, third["expected"], 0, top // 2, reasoning=None),
        said(third, third["expected"], 1, top // 2),
    ]
    whole = complete_replies(items, replies)
    assert [reply["seed"] for reply in whole[first["item_id"]]] == [0, 1, 2], "cut-off, empty and failed are out"
    assert assistant_message(replies[0]) == {
        "role": "assistant",
        "content": first["expected"],
        "reasoning_content": "work 1",
    }
    assert "reasoning_content" not in assistant_message(replies[7])

    rows = grpo_rows(items, replies, "credit")
    assert [row["item_id"] for row in rows] == [first["item_id"]], "replies that all earn alike make no group"
    assert rows[0]["prompt"] == first["messages"] and rows[0]["rewards"] == [0.5, 0.75, 0.0]
    assert rows[0]["completions"][1] == [assistant_message(replies[0])]
    assert rows[0]["reasoning_effort"] == "minimal"
    assert grpo_rows(items, replies, "correct")[0]["rewards"] == [1.0, 1.0, 0.0]
    all_right = [reply for reply in replies if reply["response"] != "0"]
    assert grpo_rows(items, all_right, "correct") == [], "plain correctness has nothing to learn where all are right"
    assert [row["item_id"] for row in grpo_rows(items, all_right, "credit")] == [first["item_id"]]
    assert REWARDS == ("credit", "correct")
    with pytest.raises(ValueError, match="reward"):
        grpo_rows(items, replies, "length")

    taught = supervised_rows(items, replies, "credit")
    assert [row["item_id"] for row in taught] == [row["item_id"] for row in rows], "the prompts the groups train on"
    assert taught[0]["messages"] == [*first["messages"], assistant_message(replies[0])], "the shortest right reply"
    tie = [said(third, third["expected"], 0, top // 2, reasoning=None), said(third, third["expected"], 1, top // 2)]
    tie.append(said(third, "0", 2, 5))
    assert supervised_rows([third], tie, "credit")[0]["messages"][-1] == {
        "role": "assistant",
        "content": third["expected"],
    }, "the earlier seed on a tie"


def test_both_kinds_of_row_split_into_training_and_validation_alike():
    items = DEV[: 4 * len(DEPTHS)]  # four sets
    top = CAPS[-1]
    replies = []
    for item in items:
        replies.append(answered(item, item["expected"], 0, completion_tokens=top // 2))
        replies.append(answered(item, item["expected"], 1, completion_tokens=top // 4))
    groups, taught = grpo_rows(items, replies, "credit"), supervised_rows(items, replies, "credit")
    assert len(groups) == len(taught) == len(items)
    train, validation = split_by_set(items, groups, 1)
    taught_train, taught_validation = split_by_set(items, taught, 1)
    assert [row["item_id"] for row in train] == [row["item_id"] for row in taught_train]
    assert [row["item_id"] for row in validation] == [row["item_id"] for row in taught_validation]
    last_set = sorted({item["set_id"] for item in items})[-1]
    assert {row["item_id"] for row in validation} == {i["item_id"] for i in items if i["set_id"] == last_set}
    assert len(train) == 3 * len(DEPTHS) and not {r["item_id"] for r in train} & {r["item_id"] for r in validation}
    assert split_by_set(items, groups, 0) == (groups, [])
    for bad in (4, 5, -1):
        with pytest.raises(ValueError, match="validation sets"):
            split_by_set(items, groups, bad)


def test_replies_from_two_prompts_join_one_pool_and_keep_where_they_came_from():
    item = DEV[0]
    top = CAPS[-1]
    plain = [answered(item, item["expected"], seed, completion_tokens=top // 2) for seed in (0, 1)]
    draft = [
        answered(item, item["expected"], 0, completion_tokens=top // 4),
        answered(item, "0", 1, completion_tokens=9),
    ]
    with pytest.raises(ValueError, match="two replies"):
        grpo_rows([item], plain + draft, "credit")
    merged = merge_sources({"plain": plain, "draft": draft})
    assert [reply["seed"] for reply in merged] == [0, 1, SEEDS_PER_SOURCE, SEEDS_PER_SOURCE + 1]
    assert [(reply["source"], reply["source_seed"]) for reply in merged] == [
        ("plain", 0),
        ("plain", 1),
        ("draft", 0),
        ("draft", 1),
    ]
    assert plain[0]["seed"] == 0 and "source" not in plain[0], "the replies passed in are left alone"
    (row,) = grpo_rows([item], merged, "credit")
    assert row["rewards"] == [0.5, 0.5, 0.75, 0.0], "replies of one length earn alike until the other source joins"
    assert grpo_rows([item], plain, "credit") == []
    assert row["prompt"] == item["messages"], "every completion is trained under the item's own prompt"
    (record,) = provenance([item], merged, "credit")
    assert record == {
        "item_id": item["item_id"],
        "completions": [
            {"source": "plain", "seed": 0, "completion_tokens": top // 2, "reward": 0.5},
            {"source": "plain", "seed": 1, "completion_tokens": top // 2, "reward": 0.5},
            {"source": "draft", "seed": 0, "completion_tokens": top // 4, "reward": 0.75},
            {"source": "draft", "seed": 1, "completion_tokens": 9, "reward": 0.0},
        ],
    }
    best = supervised_rows([item], merged, "credit")[0]["messages"][-1]
    assert best == assistant_message(draft[0]), "the label may come from either source"
    with pytest.raises(ValueError, match="outside 0"):
        merge_sources({"plain": [answered(item, "0", SEEDS_PER_SOURCE)]})


def test_a_source_is_checked_against_the_roster_and_counted_over_all_its_replies():
    items = DEV[:2]
    drafted = with_draft_instruction(items)
    assert without_draft_instruction(drafted) == items == without_draft_instruction(items)
    require_roster(items, "plain", items)
    require_roster(items, "draft", drafted)
    other_seed = generate("dev", 1, seed=1)[:2]
    assert [item["item_id"] for item in other_seed] == [item["item_id"] for item in items], "ids repeat across seeds"
    with pytest.raises(ValueError, match="not the roster"):
        require_roster(items, "plain", other_seed)

    first, second = items
    top = CAPS[-1]
    plain = [
        answered(first, first["expected"], 0, completion_tokens=top // 2),
        answered(first, first["expected"], 1, completion_tokens=2 * top),  # right, and too long to earn anything
        answered(second, second["expected"], 0, completion_tokens=top // 2),
        answered(second, None, 1, error="timeout"),
    ]
    draft = [
        answered(first, first["expected"], 0, completion_tokens=top // 4),
        answered(second, "0", 0, completion_tokens=9, finish_reason="length"),
    ]
    sources = {"plain": plain, "draft": draft}
    rows = grpo_rows(items, merge_sources(sources), "credit")
    assert [row["item_id"] for row in rows] == [first["item_id"]]
    counts = source_counts(items, sources, rows)
    assert counts["plain"] == {
        "scheduled": 4,
        "missing": 0,
        "failed": 1,
        "cut_off": 0,
        "right": 3,
        "mean_tokens_of_right": (top // 2 + 2 * top + top // 2) / 3,
        "in_training_groups": 2,
        "right_in_training_groups": 2,
    }
    assert counts["draft"]["scheduled"] == 2 and counts["draft"]["cut_off"] == 1 and counts["draft"]["right"] == 1
    assert counts["draft"]["in_training_groups"] == 1
    assert source_counts(items, {"plain": plain[:3]}, rows)["plain"]["missing"] == 1


def test_a_scripted_trace_writes_the_true_state_at_its_spacing():
    item = {
        "item_id": "x::depth-2",
        "set_id": "x",
        "query": "a",
        "expected": "14",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        "program": {
            "start": {"a": 10, "b": 3, "c": 7},
            "operations": [
                op("add", "a", amount=5),  # a 15
                op("swap", "b", "c"),  # b 7, c 3
                op("copy", "c", "b"),  # c 7
                op("swap", "a", "b"),  # a 7, b 15
                op("double", "a"),  # a 14
            ],
        },
    }
    assert scripted_trace(item, 1) == "1: a 15\n2: b 7, c 3\n3: c 7\n4: a 7, b 15\n5: a 14\na 14."
    assert scripted_trace(item, 2) == "2: a 15, b 7, c 3\n4: a 7, b 15, c 7\n5: a 14\na 14."
    assert scripted_trace(item, 5) == "5: a 14, b 15\na 14.", "c is back at its last written count"
    assert scripted_trace(item, 9) == scripted_trace(item, 5), "the last step is always written"
    still = item | {"program": {"start": {"a": 4, "b": 4}, "operations": [op("swap", "a", "b")]}}
    assert scripted_trace(still, 1) == "1: same\na 4."
    with pytest.raises(ValueError, match="every"):
        scripted_trace(item, 0)

    for real in DEV[: len(DEPTHS)]:
        for every in (1, 2, 3):
            lines = scripted_trace(real, every).split("\n")
            assert lines[-1] == f"{real['query']} {real['expected']}."
            steps = [int(line.split(":")[0]) for line in lines[:-1]]
            assert steps == sorted({*range(every, LENGTH + 1, every), LENGTH})
            state = dict(real["program"]["start"])
            for line, step in zip(lines[:-1], steps, strict=True):
                truth = run(real["program"]["start"], real["program"]["operations"][:step])
                for part in [] if line.endswith("same") else line.split(": ", 1)[1].split(", "):
                    name, count = part.rsplit(" ", 1)
                    state[name] = int(count)
                assert state == truth, (real["item_id"], every, step)

    rows = scripted_rows(DEV[:12], [1, 2], seed=0)
    assert rows == scripted_rows(DEV[:12], [1, 2], seed=0) and {row["every"] for row in rows} == {1, 2}
    first = rows[0]
    assert first["messages"][:-1] == DEV[0]["messages"] and first["reasoning_effort"] == "minimal"
    assert first["messages"][-1] == {
        "role": "assistant",
        "reasoning_content": scripted_trace(DEV[0], first["every"]),
        "content": DEV[0]["expected"],
    }


def test_a_row_trains_its_reasoning_and_its_answer_and_not_the_first_opener():
    message, thinking, text, end, eos = 90, 91, 92, 93, 94
    prompt = [1, 2, 3]
    reply = [message, thinking, 10, 11, end, message, text, 12, end, eos]
    labels = whole_reply_labels(prompt + reply, message, thinking)
    assert labels == [IGNORED] * (len(prompt) + 2) + reply[2:]
    assert sum(label != IGNORED for label in labels) == 8, "the reasoning, the second opener, the answer, the end"
    with pytest.raises(ValueError, match="no model message"):
        whole_reply_labels(prompt, message, thinking)
    with pytest.raises(ValueError, match="thinking"):
        whole_reply_labels([*prompt, message, text, 12, end, eos], message, thinking)
    with pytest.raises(ValueError, match="thinking"):
        whole_reply_labels([*prompt, message], message, thinking)


def test_an_effort_is_read_as_a_number_or_a_level_name():
    assert parse_effort("0.05") == 0.05 and isinstance(parse_effort("0"), float)
    assert parse_effort("minimal") == "minimal" and parse_effort("none") == "none"


def test_the_evaluation_refuses_an_adapter_that_is_not_the_frozen_one(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    base = ["evaluate", "--split", "dev", "--n-sets", "1", "--out"]
    monkeypatch.setattr(
        "sys.argv", [*base, str(tmp_path / "weights"), "--adapter", str(adapter), "--expect-adapter-sha256", "0" * 64]
    )
    with pytest.raises(SystemExit, match="not the adapter that was frozen"):
        evaluate_main()
    monkeypatch.setattr("sys.argv", [*base, str(tmp_path / "missing"), "--expect-adapter-sha256", "0" * 64])
    with pytest.raises(SystemExit, match="no --adapter"):
        evaluate_main()
    (adapter / "adapter_config.json").write_text("{}")
    weights = "f9c4a5b6fb0d6f7a8a4a9d1e4c7c0f6e5a6f2a2f1d7b4e3a9c8b7a6d5e4f3c2b"
    monkeypatch.setattr(
        "sys.argv",
        [*base, str(tmp_path / "config"), "--adapter", str(adapter), "--expect-adapter-config-sha256", weights],
    )
    with pytest.raises(SystemExit, match="adapter_config.json has sha256"):
        evaluate_main()
    assert not list(tmp_path.glob("*/replies.jsonl")), "all stopped before any model was loaded"


def test_rows_of_direct_answers_carry_the_effort_they_were_sampled_at():
    item = generate_chains("dev", 1, seed=0)[1]
    replies = [answered(item, item["expected"], 0, completion_tokens=3), answered(item, "0", 1, completion_tokens=3)]
    (group,) = grpo_rows([item], replies, "correct", effort="none")
    assert group["reasoning_effort"] == "none" and group["rewards"] == [1.0, 0.0]
    assert group["completions"][0] == [{"role": "assistant", "content": item["expected"]}], "no reasoning to carry"
    (row,) = supervised_rows([item], replies, "correct", effort="none")
    assert row["reasoning_effort"] == "none" and row["messages"][-1]["content"] == item["expected"]
    assert grpo_rows([item], replies, "correct")[0]["reasoning_effort"] == "minimal"
