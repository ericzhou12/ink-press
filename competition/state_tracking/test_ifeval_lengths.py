"""Regression checks for the sealed report and matched visible-word calculation."""

import json
import shutil

import pytest

from .ifeval_lengths import ROOT, summarize
from .ifeval_pairs import audit


def test_visible_word_accounting():
    report = json.loads((ROOT / "readout.json").read_bytes())
    result = audit(ROOT, report)
    assert (result["both_met"], result["neither_met"]) == (65, 8)
    assert result["by_failing_reply"] == {
        "cut_off": {"gained": 2, "lost": 0, "net": 2},
        "normal": {"gained": 2, "lost": 3, "net": -1},
        "malformed": {"gained": 0, "lost": 0, "net": 0},
    }
    data, deltas = summarize()
    assert (data["normal_both"], data["normal_only_grpo"], data["both_cut_off"]) == (73, 5, 2)
    assert data["grpo_all_normal_words"] == 10224
    assert data["words_only_grpo_finished"] == 2059
    assert result["both_normal"]["fewer_tokens_without_fewer_words"] == 21
    assert sorted(deltas) == deltas and len(deltas) == 73 and deltas[36] == -3
    assert sum(deltas) == 8165 - 9813
    assert sorted(sum(deltas) - v for v in deltas)[::72] == [-1796, -1314]
    assert data["on_shared_normal_prompts"] == {
        "release_met": 68,
        "grpo_met": 67,
        "net_word_change": -1648,
        "median_word_change": -3,
        "sum_five_largest_word_decreases": 1035,
        "net_word_change_omitting_one": [-1796, -1314],
    }


@pytest.mark.parametrize("file", ["receipt.json", "readout.json"])
def test_reject_changed_source(tmp_path, file):
    for name in ["receipt.json", "readout.json"]:
        shutil.copyfile(ROOT / name, tmp_path / name)
    with (tmp_path / file).open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="original collection"):
        summarize(tmp_path)
