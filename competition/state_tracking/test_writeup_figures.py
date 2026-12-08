"""The transfer figure's rows: which points each carries, read from the pinned readouts. No rendering."""

from .writeup_figures import tasks


def test_a_row_carries_a_supervised_point_only_where_a_supervised_adapter_ran():
    rows = dict(tasks())
    assert list(rows) == ["Inventory", "Reasoning Gym", "CRUXEval-O", "Math"]
    assert [point is None for point in rows["CRUXEval-O"]] == [False, True, False] == [p is None for p in rows["Math"]]
    assert [point[1:] for point in rows["Inventory"]] == [(49, 54), (51, 54), (54, 54)]
    assert [point[1:] for point in rows["Reasoning Gym"]] == [(95, 100), (98, 100), (95, 100)]
    assert [round(point[0]) for point in rows["Reasoning Gym"]] == [471, 419, 354]
    assert [round(point[0]) for point in rows["Inventory"]] == [453, 398, 250]
    for points in rows.values():
        release, _, grpo = points
        assert grpo[0] < release[0], "GRPO writes fewer tokens than the release on every row"
