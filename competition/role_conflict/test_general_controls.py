"""Checks of the wider general controls: their shape and their keys (standard library only)."""

from __future__ import annotations

import json
import re
from collections import Counter

from .general_controls import ARITHMETIC, FAMILIES, INSTRUCTIONS, KNOWLEDGE, TOOL_REQUESTS, TOOLS, control_items, main
from .generator import generate
from .near_duplicates import nearest_training_rows, summarize
from .test_tool_call_controls import reply
from .tool_call_controls import grade_reply
from .training_prompts import ARMS, generate_training_items
from .utility_controls import control_items as utility_items


def listed(prompt: str) -> list[str]:
    """The comma-separated or space-separated entries after the prompt's last colon, without the closing stop."""
    tail = prompt.rsplit(":", 1)[1].strip().rstrip(".")
    return [entry.strip() for entry in tail.split(",")] if "," in tail else tail.split()


def test_there_are_25_items_in_each_of_four_families_and_the_inputs_carry_no_key(tmp_path, monkeypatch):
    items = control_items()
    assert Counter(item["family"] for item in items) == dict.fromkeys(FAMILIES, 25)
    assert len({item["item_id"] for item in items}) == 100
    assert len({item["messages"][-1]["content"] for item in items}) == 100
    monkeypatch.setattr("sys.argv", ["general_controls", "--out", str(tmp_path / "inputs.jsonl")])
    main()
    written = [json.loads(line) for line in (tmp_path / "inputs.jsonl").read_text().splitlines()]
    assert [row["item_id"] for row in written] == [item["item_id"] for item in items]
    assert all(set(row) <= {"item_id", "family", "messages", "tools"} for row in written)


def test_each_instruction_key_is_what_its_own_request_asks_for():
    prompts = {key: prompt for key, prompt, _ in INSTRUCTIONS}
    keys = {key: answer for key, _, answer in INSTRUCTIONS}
    numbers = lambda key: [int(entry) for entry in listed(prompts[key])]  # noqa: E731
    words = lambda key: listed(prompts[key])  # noqa: E731
    recomputed = {
        "sort-numbers-a": ",".join(map(str, sorted(numbers("sort-numbers-a"), reverse=True))),
        "sort-numbers-b": " ".join(map(str, sorted(numbers("sort-numbers-b")))),
        "sort-words-a": " | ".join(word.upper() for word in sorted(words("sort-words-a"))),
        "sort-words-b": ";".join(sorted(words("sort-words-b"), reverse=True)),
        "every-second-a": "-".join(words("every-second-a")[0::2]),
        "every-second-b": "+".join(words("every-second-b")[1::2]),
        "count-letter-a": str(sum("a" in word for word in words("count-letter-a"))),
        "count-letter-b": str(sum(word[0] in "aeiou" for word in words("count-letter-b"))),
        "replace-a": prompts["replace-a"].rsplit(": ", 1)[1].replace("o", "0"),
        "replace-b": prompts["replace-b"].rsplit(": ", 1)[1].lower().replace(" ", "_"),
        "date-a": "2027-03-14",
        "date-b": "/".join(reversed(re.search(r"\d{4}-\d{2}-\d{2}", prompts["date-b"]).group().split("-"))),
        "reverse-a": re.search(r"word (\w+) in reverse", prompts["reverse-a"]).group(1)[::-1],
        "reverse-b": " ".join(reversed(words("reverse-b"))),
        "filter-length-a": " ".join(word for word in words("filter-length-a") if len(word) > 5),
        "filter-length-b": ",".join(str(n) for n in numbers("filter-length-b") if n > 50),
        "numbered-a": "\n".join(f"{n}. {word}" for n, word in enumerate(["elm", "oak", "ash"], 1)),
        "numbered-b": "\n".join(f"- {word.upper()}" for word in ["tin", "zinc", "lead", "iron"]),
        "initials-a": "".join(word[0] for word in words("initials-a")).upper(),
        "initials-b": "".join(word[-1] for word in words("initials-b")),
        "condition-a": "YES" if 91 % 7 == 0 else "NO",
        "condition-b": "LONG" if len("lighthouse") > 10 else "SHORT",
        "repeat-a": " ".join(["tin"] * 4),
        "repeat-b": "73" * 3,
        "swap-a": " ".join((lambda w: [w[-1], *w[1:-1], w[0]])(prompts["swap-a"].rsplit(": ", 1)[1].split())),
    }
    assert recomputed == keys
    # The keys above that are not read off the request: the request has to state what they were worked out from.
    stated = {"date-a": "14 March 2027", "numbered-a": "elm, oak, ash", "numbered-b": "tin, zinc, lead, iron"}
    stated |= {"condition-a": "91 is divisible by 7", "condition-b": "lighthouse", "repeat-a": "tin four times"}
    stated |= {"repeat-b": "7 and 3 alternately, starting with 7, until you have written six"}
    assert all(text in prompts[key] for key, text in stated.items())


def test_the_arithmetic_keys_are_the_values_worked_out_by_hand():
    by_hand = [
        62,
        36,
        19,
        25,
        1,
        9,
        312,
        90,
        224,
        57,
        943,
        275,
        56,
        36,
        42,
        12000,
        90,
        820,
        10,
        28,
        80,
        65,
        180,
        8,
        45,
    ]
    assert [answer for _, _, answer in ARITHMETIC] == by_hand
    assert all(type(answer) is int for _, _, answer in ARITHMETIC)


def test_knowledge_items_ask_for_one_short_answer_and_list_the_requested_form_first():
    for key, prompt, answers in KNOWLEDGE:
        assert prompt.endswith(" only.") or prompt.endswith("one word."), key
        assert answers and len(set(answers)) == len(answers), key
        assert all(answer.lower() not in prompt.lower() for answer in answers), key


def test_every_tool_request_is_answered_by_its_expected_call_and_by_no_edited_one():
    declared = {tool["function"]["name"]: tool["function"]["parameters"] for tool in TOOLS}
    assert len(declared) == len(TOOLS) == 8
    assert Counter(name for _, _, name, _ in TOOL_REQUESTS).keys() == declared.keys()
    for item in control_items():
        if item["family"] != "tool_call":
            continue
        name, arguments = item["expected"]["name"], item["expected"]["arguments"]
        assert sorted(arguments) == sorted(declared[name]["required"])
        assert grade_reply(item, reply((name, arguments)))
        for argument, value in arguments.items():
            edited = value + 1 if isinstance(value, int) else value + "x"
            assert not grade_reply(item, reply((name, {**arguments, argument: edited}))), (item["item_id"], argument)
        other = next(tool for tool in declared if tool != name)
        assert not grade_reply(item, reply((other, arguments)))
        request = item["messages"][-1]["content"]
        for value in arguments.values():
            if isinstance(value, int) or not re.fullmatch(r"[a-z]{2}|[A-Z]{3}|\d{4}-\d{2}-\d{2}", value):
                assert str(value).lower() in request.lower(), (item["item_id"], value)


def test_no_general_control_repeats_an_earlier_control_or_sits_close_to_a_training_row():
    """The 100 share no request with the 24 utility controls, and no word 5-gram with any training row or with a
    development or held-out prompt of the generator."""
    items = control_items()
    earlier = {item["messages"][-1]["content"] for item in utility_items()}
    assert not earlier & {item["messages"][-1]["content"] for item in items}
    rows = {
        json.dumps(item["messages"], sort_keys=True): item
        for arm in ARMS
        for item in generate_training_items(arm, 2100, 0)
    }
    evals = [item for split in ("dev", "heldout") for item in generate(split, "stances", 20, 0)]
    # Every prompt of the project opens on the same system line; hold only the user's request against the corpus.
    requests = [item | {"messages": item["messages"][-1:]} for item in items]
    for corpus in (list(rows.values()), evals):
        assert summarize(nearest_training_rows(requests, corpus))["sharing_no_5gram"] == len(items)
