import pytest

from . import gym_variation as variation


def test_aggregate_accuracy_can_hide_no_within_prompt_signal():
    good = (True, "stop", 220)
    bad = (False, "stop", 130)
    assert variation.classify([good] * 4)["mixed"] == variation.classify([bad] * 4)["mixed"] == 0
    group = variation.classify([good, bad, (False, "error", None), (False, "length", 1536)])
    assert group["mixed"] == group["shortest_wrong"] == 1
    assert group["mixed_all_stopped"] == group["shortest_wrong_all_stopped"] == 0


def test_shortest_and_pairwise_disagreement_are_different():
    group = [(True, "stop", 40), (True, "stop", 90), (False, "stop", 50), (True, "stop", 80)]
    assert variation.classify(group)["any_wrong_shorter"] == 1
    assert variation.classify(group)["shortest_wrong"] == 0
    group[2] = (False, "stop", 40)
    assert variation.classify(group)["shortest_tied"] == 1
    assert variation.classify(group)["shortest_wrong"] == 0
    with pytest.raises(ValueError, match="Unexpected grade"):
        variation.classify([*group[:3], (True, "length", 20)])


def test_two_archived_training_probes():
    result = variation.audit()
    all_rows, band, seven = (result[k] for k in ("all_graded", "accuracy_band", "proposed_seven"))
    assert [len(r["settings"]) for r in (all_rows, band, seven)] == [42, 6, 7]
    assert [r["groups"] for r in (all_rows, band, seven)] == [252, 36, 42]
    assert [r["mixed"] for r in (all_rows, band, seven)] == [14, 2, 0]
    assert [r["mixed_all_stopped"] for r in (all_rows, band, seven)] == [9, 1, 0]
    assert [r["shortest_wrong"] for r in (all_rows, band, seven)] == [6, 0, 0]
    assert [r["any_wrong_shorter"] for r in (all_rows, band, seven)] == [9, 1, 0]
    assert (seven["right"], seven["cutoffs"]) == (166, 2)
    assert (band["right"], band["stopped_miss"], band["cutoffs"]) == (109, 6, 29)
    for row in result.values():
        assert sum(row[k] for k in ("right", "stopped_miss", "cutoffs", "errors")) == 4 * row["groups"]
