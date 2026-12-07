"""CPU tests with archived development replies standing in for the two unobserved arms."""

import json

import pytest

from . import shuffle_readout as sr


def fake_run(tmp_path, name, source):
    directory = tmp_path / name
    directory.mkdir()
    for filename in ("items.jsonl", "replies.jsonl", "report.json"):
        (directory / filename).write_bytes((sr.DEV / source / filename).read_bytes())
    report = directory / "report.json"
    data = json.loads(report.read_text())
    data["adapter"] = f"/test/{name}/checkpoint-71"
    report.write_text(json.dumps(data))
    return directory / "replies.jsonl"


def test_matches_saved_dev_and_direction(tmp_path):
    shuffle = fake_run(tmp_path, "shuffle-1", "release")
    true = fake_run(tmp_path, "true-1", "e-grpo-1")
    result = sr.score(shuffle, true)
    for name in sr.SAVED:
        report = json.loads((sr.DEV / name / "report.json").read_text())
        arm = result["arms"][name]
        for field in ("mean_credit", "right", "mean_completion_tokens", "cut_off", "failed"):
            assert arm[field] == pytest.approx(report[field])
        assert arm["mean_total_tokens"] > arm["mean_completion_tokens"]
    assert result["shuffle_inside_release_length_interval"]
    assert result["against"]["e-sft-2"]["e-grpo-1"]["credit"]["difference"] == pytest.approx(0.129448, abs=1e-6)
    assert result["against"]["release"]["shuffle-1"]["credit"]["difference"] == 0
    for name in sr.TRUE:
        pair = result["against"]["shuffle-1"][name]
        assert pair["prediction_met"]
        assert pair["credit"]["difference"] == pytest.approx(0.19338, abs=1e-5)
        assert pair["accuracy_difference"] == pytest.approx(1 / 60)
        assert pair["completion_difference"] == pytest.approx(-157.76667)
        assert pair["fraction_of_shortening_retained"] is None


def test_partial_failure_and_absent_data_are_unknown(tmp_path):
    shuffle, true = tmp_path / "a", tmp_path / "b"
    rows = sr.load(str(sr.DEV / "release/replies.jsonl"))
    rows[0]["error"] = "failed"
    shuffle.write_text("\n".join(map(json.dumps, rows[:-1])))
    true.write_text("")
    result = sr.score(shuffle, true)
    assert result["shuffle_inside_release_length_interval"] is None
    assert not result["verification"]["shuffle-1"]["report_checked"]
    assert result["arms"]["shuffle-1"]["absent"] == result["arms"]["shuffle-1"]["failed"] == 1
    assert result["arms"]["true-1"]["mean_total_tokens"] is None
    primary = result["against"]["shuffle-1"]["e-grpo-1"]
    assert primary["credit"]["both_graded"] == 58
    low, high = primary["credit"]["bounds_with_missing"]
    assert high - low == pytest.approx(2 / 60)
    assert primary["prediction_met"] is None
    check = result["against"]["shuffle-1"]["true-1"]
    assert check["prediction_met"] is check["credit"]["difference"] is None


def test_worse_or_equal_credit_does_not_support_prediction(tmp_path):
    shuffle = fake_run(tmp_path, "shuffle-1", "e-grpo-1")
    true = fake_run(tmp_path, "true-1", "release")
    result = sr.score(shuffle, true)
    assert not result["shuffle_inside_release_length_interval"]
    primary = result["against"]["shuffle-1"]["e-grpo-1"]
    assert primary["fraction_of_shortening_retained"] == 1
    assert primary["prediction_met"] is False
    assert result["against"]["shuffle-1"]["true-1"]["prediction_met"] is False


def test_refuse_mismatched_metadata(tmp_path):
    shuffle = fake_run(tmp_path, "shuffle-1", "release")
    true = fake_run(tmp_path, "true-1", "release")
    with pytest.raises(ValueError, match="distinct"):
        sr.score(true, true)
    report = shuffle.with_name("report.json")
    data = json.loads(report.read_text())
    report.write_text(json.dumps(data | {"temperature": 0.8}))
    with pytest.raises(ValueError, match="temperature"):
        sr.score(shuffle, true)
    report.write_text(json.dumps(data | {"adapter": "true-1/checkpoint-71"}))
    with pytest.raises(ValueError, match="checkpoint"):
        sr.score(shuffle, true)
    shuffle.with_name("items.jsonl").write_text("")
    with pytest.raises(ValueError, match="roster"):
        sr.score(shuffle, true)


@pytest.mark.parametrize(
    "change", [{"seed": 1}, {"seed": False}, {"completion_tokens": 769}, {"prompt_tokens": None}, {"attempts": 2}]
)
def test_refuse_invalid_reply(change):
    item = {"item_id": "a", "set_id": "x", "length": 12, "expected": "1"}
    row = {"item_id": "a", "seed": 0, "completion_tokens": 3, "prompt_tokens": 4}
    with pytest.raises(ValueError):
        sr.summarize([item], [row | change])


def test_no_duplicate_or_foreign_items():
    item = {"item_id": "a", "set_id": "x"}
    row = {"item_id": "a", "seed": 0, "error": "failed"}
    with pytest.raises(ValueError, match="two replies"):
        sr.summarize([item], [row, row])
    with pytest.raises(ValueError, match="does not hold"):
        sr.summarize([item], [row | {"item_id": "foreign"}])
