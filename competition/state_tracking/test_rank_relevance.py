"""Checks for the exploratory comparison of on-path and off-path step text."""

from types import SimpleNamespace

import pytest

from .rank_relevance import contrast, lengths, readout, slope


def test_remove_question_and_position_effects_and_preserve_treatment_sign():
    # Second arm adds a question constant, a position effect and 3 extra tokens off path.
    rows = [
        ("set1", [True, False, False], [6, 9, 7], [10, 12, 12]),
        ("set1", [False, True, False], [5, 8, 6], [7, 15, 12]),
    ]
    report = readout(rows)
    assert report["outside_minus_on_adjusted"] == pytest.approx(3)
    assert report["outside_minus_on_length"] == pytest.approx({"ordinary": 0, "permuted": 3})
    assert report["omitting_set"] == {"set1": None}
    assert report["steps"]["outside"]["steps"] == 2
    assert report["steps"]["on_path"]["steps"] == 4


def test_constant_path_by_position_cannot_identify_a_difference():
    assert slope([contrast([([False, True], [5, 1]), ([False, True], [1, 5])])]) is None
    with pytest.raises(ValueError):
        contrast([([True, False], [0, 0]), ([True], [4])])


def test_token_belongs_to_region_where_it_starts():
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: SimpleNamespace(offsets=[(0, 3), (3, 6), (6, 7)]))
    assert lengths("1 abc2d", [(0, 2, 5), (5, 6, 7)], tokenizer) == [1, 1]
