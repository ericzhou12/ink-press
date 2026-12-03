import hashlib
import json

import pytest

from .inventory_transfer import dev_items
from .varloop_reading import analyze, roster_bytes


def gold():
    return [
        {"item_id": item["item_id"], "seed": 0, "response": item["expected"], "finish_reason": "stop", "error": None}
        for item in dev_items()
        if not item["neutral_mention"]
    ]


def test_key_free_collector_hash_and_stable_order():
    payload = roster_bytes()
    assert hashlib.sha256(payload).hexdigest() == "3b0135e0566aa8cbd517df29b0b36e23033e5ba009a2ea992eb06f02c5696e05"
    items = [json.loads(line) for line in payload.splitlines()]
    ids = [item["item_id"] for item in items]
    assert ids == sorted(set(ids)) and len(ids) == 64
    assert all(set(item) == {"item_id", "messages"} for item in items)


def test_matched_contrast_uses_inventories_and_both_questions():
    affected = {
        i["item_id"] for i in dev_items() if i["switch_required"] and i["wording"] == 1 and i["source"] == "field"
    }
    one = [dict(row, response="incorrect") if row["item_id"] in affected else row for row in gold()]
    report = analyze(reversed(one), gold(), gold())
    assert report["by_depth"][1]["cells"]["switch/background_first"] == {
        "planned": 8,
        "available": 8,
        "joint_correct": 0,
        "by_requested_source": {
            "field": {"planned": 8, "available": 8, "correct": 0},
            "note": {"planned": 8, "available": 8, "correct": 8},
        },
    }
    assert all(cell["joint_correct"] == 8 for cell in report["by_depth"][2]["cells"].values())
    primary = report["background_first_switch"]
    assert primary["three_only"] == sorted(primary["by_inventory"])
    assert primary["one_only"] == [] and primary["three_minus_one"] == 1
    assert primary["exact_two_sided_sign_p"] == 2 / 2**8
    assert report["switch_interaction_background_minus_selected"] == 1


def test_missing_invalid_or_unscheduled_rows():
    rows = gold()
    affected = {
        i["item_id"] for i in dev_items() if i["switch_required"] and i["wording"] == 1 and i["source"] == "field"
    }
    key = next(r["item_id"] for r in rows if r["item_id"] in affected)
    missing = [r for r in rows if r["item_id"] != key]
    capped = [dict(r, finish_reason="length") if r["item_id"] == key else r for r in rows]
    report = analyze(missing, capped, rows)
    assert report["by_depth"][1]["reply_status"]["rows_missing"] == 1
    assert report["by_depth"][2]["cells"]["switch/background_first"] == {
        "planned": 8,
        "available": 8,
        "joint_correct": 7,
        "by_requested_source": {
            "field": {"planned": 8, "available": 8, "correct": 7},
            "note": {"planned": 8, "available": 8, "correct": 8},
        },
    }
    assert report["by_depth"][1]["cells"]["switch/background_first"]["by_requested_source"]["field"]["available"] == 7
    primary = report["background_first_switch"]
    assert primary["available_at_both"] == 7 and primary["planned"] == 8
    assert primary["three_minus_one"] is None and primary["exact_two_sided_sign_p"] is None
    assert report["switch_interaction_background_minus_selected"] is None
    for bad in (rows[0], dict(rows[0], seed=1), dict(rows[0], item_id="unknown")):
        with pytest.raises(ValueError, match="Duplicate or unexpected"):
            analyze(rows + [bad], rows, rows)
