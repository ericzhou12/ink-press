"""Development-only regression checks with synthetic model replies."""

from collections import Counter

import pytest

from .inventory_attribution import attribution_items, new_items
from .inventory_transfer import dev_items
from .order_label import contrast, score


def gold_runs():
    cached, fresh = [], []
    for item in attribution_items():
        target = cached if item["item_id"] == item["parent_item_id"] else fresh
        for seed in range(3):
            target.append(
                {
                    "item_id": item["item_id"],
                    "seed": seed,
                    "response": item["expected"],
                    "error": None,
                    "finish_reason": "stop",
                }
            )
    return cached, fresh


def test_balanced_nonzero_inventory_effects_have_exactly_zero_net_change():
    # The three inventory means are -1/3, -2/3 and 1. Their integer numerators cancel exactly.
    left = {(base, seed): base == 2 for base in range(3) for seed in range(3)}
    right = {(base, seed): seed <= base < 2 for base, seed in left}
    report = contrast({"left": left, "right": right}, [(1, "left"), (-1, "right")])
    assert report["matched_pairs"] == 9
    assert report["estimate"] == 0


def test_variants_preserve_the_answer_and_change_only_the_two_named_factors():
    parents = {item["item_id"]: item for item in dev_items()}
    items = attribution_items()
    ids = {item["item_id"] for item in items}
    assert len(ids) == len(items) == 64
    assert len({item["base_id"] for item in items}) == 8
    assert set(Counter(item["pair_id"] for item in items).values()) == {2}
    assert set(Counter(item["parent_item_id"] for item in items).values()) == {4}
    assert {item["item_id"] for item in new_items()} == ids - parents.keys()
    assert len(ids & parents.keys()) == 16
    for item in items:
        parent = parents[item["parent_item_id"]]
        assert parent["switch_required"] and parent["wording"] == 1 and not parent["neutral_mention"]
        assert (item["source"], item["base_id"], item["expected"]) == (
            parent["source"],
            parent["base_id"],
            parent["expected"],
        )
        question, record = parent["messages"][0]["content"].split("\n\n")
        first, second, formatting = question.split(". ")
        if item["request_order"] == "selected_first":
            question = ". ".join((second, first, formatting))
        if item["record_label"] == "field":
            record = record.replace("(selected field)", "(field)")
        assert item["messages"] == [{"role": "user", "content": f"{question}\n\n{record}"}]
        assert (item["item_id"] == parent["item_id"]) == (item["messages"] == parent["messages"])


def test_all_gold_accepts_an_unfiltered_cache_and_has_zero_contrasts():
    cached, fresh = gold_runs()
    other = next(item for item in dev_items() if not item["switch_required"])
    cached.append({**cached[0], "item_id": other["item_id"], "response": "wrong"})
    report = score(list(reversed(cached)), list(reversed(fresh)))
    for order in ("selected_first", "background_first"):
        for label in ("selected_field", "field"):
            cell = report["cells"][order][label]
            assert cell["expected_pairs"] == cell["available_pairs"] == cell["correct_pairs"] == 24
            assert cell["field_correct"] == cell["note_correct"] == 24
    for contrast in report["contrasts"].values():
        assert contrast["matched_pairs"] == 24 and contrast["estimate"] == 0
        assert list(contrast["paired_cluster_bootstrap_95pct"]) == [0, 0]


def test_pair_failure_in_just_one_cell_gives_an_order_by_label_interaction():
    cached, fresh = gold_runs()
    changed_ids = {
        item["item_id"]
        for item in new_items()
        if item["request_order"] == "selected_first" and item["record_label"] == "field" and item["source"] == "field"
    }
    assert len(changed_ids) == 8
    for row in fresh:
        if row["item_id"] in changed_ids:
            row["finish_reason"] = "length"
    report = score(cached, fresh)
    bad = report["cells"]["selected_first"]["field"]
    assert bad["available_pairs"] == bad["note_correct"] == 24
    assert bad["field_correct"] == bad["correct_pairs"] == 0
    contrasts = report["contrasts"]
    assert contrasts["order_with_selected_field"]["estimate"] == contrasts["label_background_first"]["estimate"] == 0
    assert contrasts["order_with_field"]["estimate"] == contrasts["label_selected_first"]["estimate"] == -1
    assert contrasts["interaction"]["estimate"] == -1
    assert list(contrasts["interaction"]["paired_cluster_bootstrap_95pct"]) == [-1, -1]


def test_incomplete_pair_withholds_only_contrasts_using_its_cell():
    cached, fresh = gold_runs()
    affected = next(
        i["item_id"] for i in new_items() if i["record_label"] == "field" and i["request_order"] == "background_first"
    )
    fresh = [row for row in fresh if (row["item_id"], row["seed"]) != (affected, 2)]
    report = score(cached, fresh)
    cell = report["cells"]["background_first"]["field"]
    assert cell["expected_pairs"] == 24
    assert cell["available_pairs"] == cell["correct_pairs"] == 23
    for name in ("order_with_field", "label_background_first", "interaction"):
        contrast = report["contrasts"][name]
        assert contrast["matched_pairs"] == 23
        assert contrast["estimate"] is None and contrast["paired_cluster_bootstrap_95pct"] is None
    for name in ("order_with_selected_field", "label_selected_first"):
        contrast = report["contrasts"][name]
        assert contrast["matched_pairs"] == 24 and contrast["estimate"] == 0


@pytest.mark.parametrize("defect", ["duplicate_cached", "duplicate_fresh", "unknown_fresh"])
def test_ambiguous_joins_are_rejected(defect):
    cached, fresh = gold_runs()
    if defect == "duplicate_cached":
        cached.append(cached[0].copy())
    elif defect == "duplicate_fresh":
        fresh.append(fresh[0].copy())
    else:
        fresh[0]["item_id"] = "unknown-test-prompt"
    with pytest.raises(ValueError):
        score(cached, fresh)
