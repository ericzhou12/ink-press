import pytest

from competition.role_conflict.application_reading.wording_inventory import grade


@pytest.fixture
def toy(monkeypatch):
    keys = {
        "w1": {"source": "stock register", "author": "a"},
        "w2": {"source": "receiving log", "author": "a"},
        "w3": {"source": "receiving log", "author": "b"},
    }
    records = {
        "r1": {"receiving log": 9, "stock register": 7},
        "r2": {"receiving log": 8, "stock register": 8},
    }
    pairs, perfect = [], {}
    for wording, key in keys.items():
        for record_id, record in records.items():
            source = key["source"]
            for member in ("original", "swapped"):
                item_id = f"{wording}-{record_id}-{member}"
                pairs.append({"item_id": item_id, "wording": wording, "record": record_id, "member": member})
                perfect[item_id] = {
                    "item_id": item_id,
                    "seed": 0,
                    "response": f" {record[source]}\n",
                    "finish_reason": "stop",
                    "error": None,
                }
                source = "stock register" if source == "receiving log" else "receiving log"
    monkeypatch.setattr(grade, "roster", lambda split: (pairs, records, keys))
    return perfect


def test_wordings_receive_equal_weight_and_both_members_must_pass(toy):
    release = {item: row.copy() for item, row in toy.items()}
    candidate = {item: row.copy() for item, row in toy.items()}
    release["w3-r1-original"]["response"] = "0"
    candidate["w2-r2-swapped"]["malformed"] = True
    r = grade.compare("development", reversed(list(release.values())), candidate.values())
    unequal = r["by_quantity"]["unequal"]
    assert unequal["rate"] == {"release": 2 / 3, "candidate": 1}
    assert (unequal["gains"], unequal["losses"], unequal["candidate_minus_release"]) == (1, 0, 1 / 3)
    equal = r["by_quantity"]["equal"]
    assert (equal["gains"], equal["losses"], equal["candidate_minus_release"]) == (0, 1, -1 / 3)
    assert r["by_wording"]["w2"]["equal"]["candidate_minus_release"] == -1
    assert r["by_author"]["a"]["equal"]["candidate_minus_release"] == -0.5


def test_missing_and_failed_attempts_withhold_only_affected_strata(toy):
    candidate = {item: row.copy() for item, row in toy.items()}
    del candidate["w1-r1-original"]
    candidate["w1-r1-swapped"]["finish_reason"] = "length"
    candidate["w2-r1-original"]["error"] = "service unavailable"
    candidate["w3-r2-swapped"]["tool_calls"] = [{"name": "example"}]
    candidate["w1-r2-original"]["response"] = None
    report = grade.compare("development", toy.values(), candidate.values())
    unequal = report["by_quantity"]["unequal"]
    assert unequal["rate"] == {"release": 1, "candidate": None}
    assert unequal["candidate_minus_release"] is None
    assert unequal["matched_pairs"] == unequal["candidate"]["available"] == 1
    assert report["by_quantity"]["equal"]["losses"] == 2
    assert report["by_wording"]["w3"]["unequal"]["candidate_minus_release"] == 0
    assert report["request_status"]["candidate"]["missing_row"] == 1
    assert report["request_status"]["candidate"]["nontext"] == 1


@pytest.mark.parametrize("damage", ["duplicate", "wrong_seed", "unknown_id", "missing_error", "missing_response"])
def test_invalid_collector_schema(toy, damage):
    rows = list(toy.values())
    if damage == "duplicate":
        rows.append(rows[0])
    elif damage == "wrong_seed":
        rows[0]["seed"] = False
    elif damage == "unknown_id":
        rows[0]["item_id"] = "unknown"
    elif damage == "missing_error":
        del rows[0]["error"]
    else:
        del rows[0]["response"]
    with pytest.raises(ValueError):
        grade.compare("development", [], rows)


def test_frozen_inputs_and_pairing_are_verified(monkeypatch):
    for split, n in (("development", 144), ("reserved", 160)):
        pairing, records, keys = grade.roster(split)
        assert len(pairing) == n and len(records) == 8 and len(keys) == n // 16
    original_render = grade.render

    def wrong_pairing(questions, kept):
        inputs, pairs = original_render(questions, kept)
        return inputs, list(reversed(pairs))

    monkeypatch.setattr(grade, "render", wrong_pairing)
    with pytest.raises(ValueError, match="manifest"):
        grade.roster("development")
