"""Check that the diagnostic can see both snapshots without assuming which one is current."""

import pytest

from .swap_snapshots import audit, impact, pairs, snapshots

BINS = ["jade", "acorn"]


def test_order_of_bins_and_order_of_snapshots_are_separate():
    text = "Step 4: Swap. A=29, J=13 -> jade=29; acorn=13.\n5 swap: j=29, a=13 (before J=13,A=29)"
    notes = snapshots(text)
    assert pairs(notes[4], BINS) == [(13, 29), (29, 13)]
    assert pairs(notes[5], BINS) == [(29, 13), (13, 29)]
    assert pairs(notes[4], BINS[::-1]) == [(29, 13), (13, 29)]


@pytest.mark.parametrize(
    "text",
    [
        "4 Swap J=13, B=29",
        "4 Swap J=13, jade=29",
        "4 swap 13,29",
        "4 copy J=13,A=29",
        "4 Swap J=13, A=29.5",
        "4 Swap J=13,A=29\n4 Swap J=29,A=13",
        "14 swap J=13,A=29",
    ],
)
def test_abstain(text):
    assert pairs(snapshots(text)[4], BINS) == []


def test_rank_dependence():
    assert impact([4, 3, 2, 1], {0}) == {
        "vetoes": 1,
        "groups_changed": 1,
        "scores_changed": 4,
        "other_scores_changed": 3,
        "sign_flips": 2,
    }
    assert impact([4, 3, 2, 1], {3})["scores_changed"] == 0
    assert impact([4, 3, 1, 1], {3})["scores_changed"] == 2
    with pytest.raises(ValueError, match="drop"):
        impact([1, 0], {0})


def test_training_only_recount():
    result = audit()
    c, e = result["counts"], result["effects"]
    assert (c["groups"], c["all_correct_groups"]) == (282, 280)
    assert (c["eligible"], c["parsed"], c["multiple"], c["both_frames"]) == (3976, 2661, 297, 230)
    assert c["pre_then_post"] == c["pre_then_post_correct_final"] == 195
    assert (c["post_then_pre"], c["first_mismatch"], c["last_mismatch"]) == (5, 202, 11)
    assert e["pre_then_post_only"] == {
        "vetoes": 155,
        "groups_changed": 89,
        "scores_changed": 399,
        "other_scores_changed": 257,
        "sign_flips": 98,
    }
    assert (e["first"]["scores_changed"], e["last"]["scores_changed"]) == (400, 30)
    assert (e["shortest"]["sign_flips"], e["longest"]["sign_flips"]) == (535, 0)
    assert (e["shortest"]["scores_changed"], e["longest"]["scores_changed"]) == (2240, 12)
