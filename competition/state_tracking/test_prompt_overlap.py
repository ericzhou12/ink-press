"""Check the boundary between repeating a full prompt and reusing a short sequence of updates."""

from .prompt_overlap import pattern, report


def item(a, b, c, *, op="swap", flipped=False, irrelevant="add"):
    return {
        "depth": 2,
        "query": a,
        "program": {
            "start": {a: 1, b: 2, c: 3},
            "operations": [
                {"kind": irrelevant, "bins": [c], "amount": 1},
                {"kind": "add", "bins": [b], "amount": 4},
                {"kind": op, "bins": [b, a] if flipped else [a, b]},
            ],
        },
    }


def test_renaming_and_swaps_preserve_the_pattern_but_copy_is_directional():
    original = item("a", "b", "c")
    changed = item("z", "y", "x", flipped=True)
    changed["program"]["start"]["y"] = 27
    changed["program"]["operations"][1]["amount"] = 7
    for relevant in (True, False):
        assert pattern(original, relevant=relevant) == pattern(changed, relevant=relevant)
    copy = item("a", "b", "c", op="copy")
    other = item("a", "b", "c", op="copy", flipped=True)
    assert pattern(copy, relevant=False) != pattern(other, relevant=False)


def test_only_the_shorter_comparison_discards_irrelevant_operations():
    a, b = item("a", "b", "c"), item("a", "b", "c", irrelevant="remove")
    assert pattern(a, relevant=False) != pattern(b, relevant=False)
    assert pattern(a, relevant=True) == pattern(b, relevant=True)


def test_frozen_prompt_counts_include_all_scheduled_questions():
    result = report()
    assert result["training_questions"] == 282
    for split, count in (("dev", 19), ("heldout", 20)):
        values = result[split]
        assert values["questions"] == 60
        assert values["full_pattern_matches"] == 0
        assert values["relevant_pattern_matches"] == count
        assert values["by_depth"] == {1: 10, 2: 9, 4: count - 19, 6: 0, 8: 0, 10: 0}
    assert result["heldout"]["max_user_only_word_5gram_share"] == 0
    assert result["heldout"]["max_word_5gram_share"] == 1 / 133
    assert result["dev"]["max_word_5gram_share"] == 5 / 167
    assert result["dev"]["max_user_only_word_5gram_share"] == 4 / 162
