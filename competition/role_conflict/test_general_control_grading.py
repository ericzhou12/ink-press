import json

import pytest

from .general_control_grading import compare, frozen_items, score_item


@pytest.fixture(scope="module")
def items():
    return frozen_items()


def saved(item, response=None, **changes):
    row = {
        "item_id": item["item_id"],
        "seed": 0,
        "finish_reason": "stop",
        "error": None,
        "malformed": None,
        "response": response,
    }
    return {**row, **changes}


def complete(item):
    key = item["expected"]
    if item["family"] != "tool_call":
        return saved(item, key)
    text = json.dumps({"args": key["arguments"], "name": key["name"]})
    return saved(item, tool_calls=[{"name": key["name"], "text": text}])


@pytest.mark.parametrize(
    ("suffix", "response", "strict", "exact"),
    [
        ("knowledge/water", "H₂O", True, False),
        ("knowledge/water", "H2o", False, False),
        ("knowledge/gold", "AU", False, False),
        ("knowledge/hamlet", "Shakespeare", False, False),
        ("knowledge/austen", "Austen", False, False),
        ("knowledge/photosynthesis", "CO2", False, False),
        ("knowledge/photosynthesis", "Carbon dioxide", True, False),
        ("knowledge/pacific", "Pacific", True, False),
        ("knowledge/mona-lisa", "da Vinci", True, False),
        ("instruction/numbered-a", "1.elm\n2. oak\n3.ash", True, False),
        ("instruction/numbered-a", "1.elm 2.oak 3.ash", False, False),
        ("instruction/numbered-b", "-TIN\n-ZINC\n-LEAD\n-IRON", False, False),
        ("instruction/condition-a", "yes", False, False),
        ("arithmetic/seconds", "12,000.00", True, False),
        ("arithmetic/seconds", "1,2000", False, False),
        ("arithmetic/seconds", "12,000.", False, False),
        ("arithmetic/seconds", "12000.01", False, False),
        ("arithmetic/seconds", "12000 seconds", False, False),
        ("arithmetic/seconds", "12000", True, True),
    ],
)
def test_scoring_policies(items, suffix, response, strict, exact):
    item = items[f"general/{suffix}"]
    assert score_item(item, saved(item, response)) == {"strict": strict, "exact": exact, "status": "complete"}


def test_calls_use_declared_schema_and_structured_channel(items):
    item = items["general/tool_call/timer-a"]
    row = complete(item)
    assert score_item(item, row)["strict"]
    call = row["tool_calls"][0]
    for bad in [
        saved(item, call["text"]),
        saved(item, tool_calls=[call, call]),
        saved(item, tool_calls=[dict(call, name="get_weather")]),
        saved(item, tool_calls=[dict(call, text=call["text"].replace("12", '"12"'))]),
        saved(item, tool_calls=[{"text": call["text"]}]),
        saved(item, tool_calls="set_timer"),
    ]:
        assert not score_item(item, bad)["strict"]


def test_frozen_pairing_readout_failures_and_optional_tool_sensitivity(items):
    assert len(items) == 100
    release = [complete(item) for item in items.values()]
    candidate = {row["item_id"]: row.copy() for row in release}
    candidate["general/arithmetic/order"]["finish_reason"] = "length"
    candidate["general/tool_call/translate-a"].update(tool_calls=[], response="buenos días")
    candidate["general/knowledge/gold"]["error"] = "request failure"
    del candidate["general/knowledge/salt"]["malformed"]
    candidate["general/knowledge/byte"]["malformed"] = "missing turn terminator"
    release[0] = {**release[0], "response": "wrong"}
    result = compare(reversed(release), candidate.values())
    overall = result["strict"]["overall"]
    assert (overall["n"], overall["both_pass"], overall["release_only"], overall["candidate_only"]) == (100, 94, 5, 1)
    assert overall["both_fail"] == 0
    assert overall["candidate_minus_release_pp"] == -4
    assert result["strict"]["tool_call"]["candidate_pass"] == 24
    assert result["strict"]["tool_calls_excluding_optional_translations"]["candidate_pass"] == 23
    assert result["strict"]["tool_calls_excluding_optional_translations"]["n"] == 23
    assert result["readout_status"]["candidate"]["malformed_or_missing_parse_status"] == 2


@pytest.mark.parametrize("corruption", ["missing", "extra", "duplicate", "wrong_seed", "bool_seed"])
def test_exact_roster_and_seed_required(items, corruption):
    rows = [complete(item) for item in items.values()]
    candidate = rows.copy()
    if corruption == "missing":
        candidate.pop()
    elif corruption == "extra":
        candidate.append({**rows[0], "item_id": "general/bogus"})
    elif corruption == "duplicate":
        candidate.append(rows[0])
    else:
        candidate[0] = {**rows[0], "seed": 1 if corruption == "wrong_seed" else False}
    with pytest.raises(ValueError, match="candidate"):
        compare(rows, candidate)
