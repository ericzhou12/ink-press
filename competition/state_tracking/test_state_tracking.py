"""Checks of the bin machine and of the items built on it (standard library only)."""

from __future__ import annotations

import pytest

from .generator import DEPTHS, LENGTH, POOLS, ROUTING, SPLITS, TEMPLATES, generate
from .machine import OPERATIONS, depends_on, run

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


def test_two_lazy_readings_score_under_a_third_at_every_depth():
    """Answering with the asked bin's starting count, or applying only the lines that name it, is right on fewer
    than a third of the items at each depth."""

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

    items = generate("dev", 150, seed=0)
    for depth in DEPTHS:
        at_depth = [item for item in items if item["depth"] == depth]
        starting = sum(str(item["program"]["start"][item["query"]]) == item["expected"] for item in at_depth)
        named = sum(str(named_lines_only(item)) == item["expected"] for item in at_depth)
        assert starting / len(at_depth) < 1 / 3 and named / len(at_depth) < 1 / 3, (depth, starting, named)
