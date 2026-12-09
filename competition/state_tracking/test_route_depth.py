"""Check the paired measurements and detect differences in archived route-depth conclusions."""

from .route_depth import audit


def test_archive_by_depth():
    result = audit()
    primary = result["three_decoding_seeds"]
    assert sum(row["n"] for row in primary["depth"].values()) == 180
    assert all(row["n"] == 30 for row in primary["depth"].values())
    assert primary["depth"][10]["percent_saved_common"] == 40.17
    assert primary["depth"][2]["percent_saved_common"] < primary["depth"][2]["percent_saved"]
    assert primary["deep_minus_shallow_saved_tokens"] == 19.8
    assert primary["set_bootstrap_95_interval"][0] < 0 < primary["set_bootstrap_95_interval"][1]

    fresh = result["three_training_seeds"]
    assert set(fresh) == {"seed0", "seed2", "seed3"}
    for adapter in fresh.values():
        assert all(row["n"] == row["common_correct"] == 6 for row in adapter["depth"].values())
        assert all(row["percent_saved"] > 33 for row in adapter["depth"].values())
        assert adapter["deep_minus_shallow_saved_tokens"] < 0
