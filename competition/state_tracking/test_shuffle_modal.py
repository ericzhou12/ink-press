"""Exercise both input pipelines without contacting Modal or loading a model."""

import json

import pytest

pytest.importorskip("modal")
from . import shuffle_modal as runner  # noqa: E402


def test_training_and_blind_collection(tmp_path):
    validation, inputs = [], []
    for arm, seed in (("shuffle-1", 0), ("true-1", 1)):
        out = tmp_path / arm
        path, record = runner.prepare(arm, out)
        assert record["training_seed"] == seed
        assert len(path.read_bytes().splitlines()) == 282
        validation.append(path.with_name(path.name + ".validation").read_bytes())
        args = runner.requests_for(out, tmp_path / arm / "checkpoint-71")
        assert args[args.index("--seeds") + 1] == "0"
        assert args[args.index("--max-tokens") + 1] == "768"
        assert args[args.index("--concurrency") + 1] == "1"
        assert runner.sha(out / "items.jsonl") == runner.ROSTER
        rows = [json.loads(line) for line in (out / "inputs.jsonl").read_bytes().splitlines()]
        assert len({r["item_id"] for r in rows}) == len(rows) == 60
        assert all(set(r) == {"item_id", "messages"} for r in rows)
        inputs.append(rows)
        with pytest.raises(FileExistsError):
            runner.prepare(arm, out)
    assert validation[0] == validation[1]
    assert inputs[0] == inputs[1]


def test_no_unregistered_arm_or_changed_recipe(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Unregistered"):
        runner.prepare("release", tmp_path / "bad")
    monkeypatch.setattr(runner, "RECIPE", "0" * 64)
    with pytest.raises(ValueError, match="Changed recipe"):
        runner.prepare("true-1", tmp_path / "bad")
