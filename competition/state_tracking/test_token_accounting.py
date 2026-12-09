"""Check strict reversals separately from ties, omitted pairs and changes in the turn boundary."""

import pytest

from .token_accounting import compare, measure, pinned, rank_changes


class Letters:
    eos_token_id = 5

    @staticmethod
    def encode(text, *, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))

    @staticmethod
    def convert_tokens_to_ids(tokens):
        assert tokens == ["<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>"]
        return [1, 2, 3, 4]


def row(text, finish="stop"):
    return {"reasoning": text, "response": "4", "completion_tokens": len(text) + 8, "finish_reason": finish}


def test_identity_and_error_priority():
    result = rank_changes([0.6, 0.5, 0.5, 0], [True, True, True, False], [10, 15, 15, 1])
    assert not any(result.values())


def test_tie_is_not_a_reversal():
    result = rank_changes([1, 0], [True, True], [12, 12])
    assert result == {
        "changed_groups": 1,
        "changed_best_set": 1,
        "changed_scores": 2,
        "opposite_signs": 0,
        "new_zeros": 2,
        "strict_pair_reversals": 0,
        "constant_groups": 1,
    }


def test_opposite_order():
    result = rank_changes([1, 0.5, 0.25, 0], [True] * 4, [4, 3, 2, 1])
    assert result["opposite_signs"] == 4 and result["strict_pair_reversals"] == 6
    assert result["changed_best_set"] == 1 and result["new_zeros"] == 0


def test_exact_ids_and_channel_boundaries():
    ids = [1, 2, 65, 66, 3, 1, 4, 52, 3, 5]
    assert measure(row("AB"), Letters(), ids)["tokens"] == 2
    with pytest.raises(ValueError, match="training sequence"):
        measure(row("BA"), Letters(), ids)
    with pytest.raises(ValueError, match="one final"):
        measure(row("AB") | {"response": "44"}, Letters())


def test_cutoffs_only_in_character_check():
    first = {0: row("a b\n"), 1: row("d", "length")}
    second = {0: row("xy"), 1: row("zz")}
    result = compare(first, second, Letters())
    assert result["joint_stops"] == 1
    assert result["including_cutoffs_characters"] == {"first": 5, "second": 4, "second_shorter": 1}
    assert result["first"] == {"tokens": 4, "characters": 4, "fields": 2, "lines": 1}
    assert result["second_more_tokens_per_character"] == 0
    assert result["tokens_per_character_relative_change"] == 0


def test_no_pair_substitution():
    with pytest.raises(ValueError, match="Mismatched"):
        compare({1: row("x")}, {2: row("y")}, Letters())
    with pytest.raises(ValueError, match="No joint"):
        compare({1: row("x")}, {1: row("y", "length")}, Letters())


def test_changed_manifest(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Changed input"):
        pinned(path, "0" * 64)
