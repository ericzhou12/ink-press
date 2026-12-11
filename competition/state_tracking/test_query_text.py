"""Recompute the switch panel from the English alone using forward count and path propagation."""

import hashlib
import re
from collections import Counter, defaultdict

from .query_switch import build


def solve(text):
    """Return displayed start, step text, queried name, and final (count, arithmetic, routing)."""
    history, question = text.split("\n\n")
    opening, *steps = history.splitlines()
    assert len(steps) == 12
    counts = re.fullmatch(r"To begin with, (.+)\.", opening)[1].split(", ")
    start = {}
    for part in counts:
        value, name = re.fullmatch(r"(\d+) units are in the ([a-z]+) bin", part).groups()
        start[name] = int(value)
    assert len(counts) == len(start) == 4
    state = {name: (value, 0, 0) for name, value in start.items()}

    def arithmetic(target, delta):
        value, operations, routes = state[target]
        state[target] = (value + delta, operations + 1, routes)

    def routed(source):
        value, operations, routes = state[source]
        return value, operations, routes + 1

    for index, instruction in enumerate(steps, 1):
        number, step = instruction.split(". ", 1)
        assert number == str(index)
        if m := re.fullmatch(r"Put (\d+) more units into the (\w+) bin\.", step):
            arithmetic(m[2], int(m[1]))
        elif m := re.fullmatch(r"Remove (\d+) units from the (\w+) bin\.", step):
            arithmetic(m[2], -int(m[1]))
        elif m := re.fullmatch(r"Make the (\w+) bin hold twice what it holds now\.", step):
            arithmetic(m[1], state[m[1]][0])
        elif m := re.fullmatch(r"Shift (\d+) units out of the (\w+) bin and into the (\w+) bin\.", step):
            assert m[2] != m[3]
            arithmetic(m[2], -int(m[1]))
            arithmetic(m[3], int(m[1]))
        elif m := re.fullmatch(r"Change the (\w+) bin so that its count equals that of the (\w+) bin\.", step):
            assert m[1] in state and m[1] != m[2]
            state[m[1]] = routed(m[2])
        elif m := re.fullmatch(r"Exchange what the (\w+) bin holds with what the (\w+) bin holds\.", step):
            assert m[1] != m[2]
            state[m[1]], state[m[2]] = routed(m[2]), routed(m[1])
        else:
            raise AssertionError(step)
        assert all(value >= 0 for value, _, _ in state.values())
    query = re.fullmatch(
        r"When every step is done, how many units does the (\w+) bin hold\? Reply with only the number\.", question
    )[1]
    return start, tuple(steps), query, state[query]


def test_queries_from_displayed_text():
    items = build()
    assert len(items) == len({row["item_id"] for row in items}) == 72
    assert len({row["messages"][1]["content"] for row in items}) == 72
    assert Counter(row["position"] for row in items) == {1: 36, 2: 12, 3: 12, 4: 12}
    assert Counter(row["depth"] for row in items) == {2: 24, 4: 24, 6: 24}
    groups = defaultdict(list)
    for row in items:
        text = row["messages"][1]["content"]
        assert hashlib.sha256(text.encode()).hexdigest()[:24] == row["item_id"]
        start, steps, target, result = solve(text)
        value, arithmetic, routing = result
        assert 10 <= value <= 99 and row["expected"] == str(value)
        assert arithmetic > 0 and routing > 0 and arithmetic + routing == row["depth"]
        assert row["query"] == target and list(start).index(target) + 1 == row["position"]
        assert row["alternate"] != row["expected"]
        groups[row["block"]].append((row["order"], start, steps, target, result))

    assert len(groups) == 18
    expected = {(r["block"], r["order"], r["query"]): r["expected"] for r in items}
    for row in items:
        other = next(name for _, _, _, name, _ in groups[row["block"]] if name != row["query"])
        assert row["alternate"] == expected[row["block"], row["order"], other]
    histories = set()
    for group in groups.values():
        assert len(group) == 4
        assert {order for order, *_ in group} == {0, 1}
        assert len({steps for _, _, steps, _, _ in group}) == 1
        assert len({result[1:] for *_, result in group}) == 1
        assert len({result[0] for *_, result in group}) == 2
        answers = {target: result[0] for _, _, _, target, result in group}
        assert len(answers) == 2 and len(set(answers.values())) == 2
        orders = []
        for order in (0, 1):
            rows = [(start, target) for i, start, _, target, _ in group if i == order]
            assert len(rows) == 2 and {target for _, target in rows} == set(answers)
            assert list(rows[0][0].items()) == list(rows[1][0].items())
            orders.append(rows[0][0])
        assert orders[0] == orders[1]
        assert {next(iter(start)) for start in orders} == set(answers)
        a, b = answers
        exchange = {a: b, b: a}
        assert [exchange.get(name, name) for name in orders[0]] == list(orders[1])
        histories.add((tuple(sorted(orders[0].items())), group[0][2]))
    assert len(histories) == 18
