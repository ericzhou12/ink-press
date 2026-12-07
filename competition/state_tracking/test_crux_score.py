"""The offline CRUXEval-O literal grader, coverage accounting and paired estimates."""

import json
import sys

import pytest

from .crux_score import CAP, MAX_CHARS, literal, main, score


def reply(uid, text="1", tokens=120, **overrides):
    return {
        "item_id": uid,
        "response": text,
        "seed": 0,
        "finish_reason": "stop",
        "completion_tokens": tokens,
        "prompt_tokens": 20,
    } | overrides


def key(*names):
    return [{"item_id": name, "expected": "1"} for name in names]


def test_compare_typed_literals_recursively():
    assert literal(" {'x': [None, -3], 'y': (True, 'z')} ") == literal("""{"y": (True,"z"), "x": [None,-3]}""")
    assert literal("'#'") == literal('"#"')
    for a, b in [("True", "1"), ("(1,)", "[1]"), ("{1: [True]}", "{1: [1]}"), ("{1: 0}", "{1.0: 0}"), ("b'x'", "'x'")]:
        assert literal(a) != literal(b)


@pytest.mark.parametrize(
    "answer",
    [
        "",
        None,
        "1 + 1",
        "2 # final",
        "The answer is 2",
        "2\n3",
        "f'{3}'",
        "'a' 'b'",
        "[(1]",
        "```python\n1\n```",
        "2**10000000000",
        "1e10000",
        "[" * 250 + "]" * 250,
        "1" * (MAX_CHARS + 1),
        "[" + "0," * 300 + "]",
    ],
)
def test_only_one_bounded_literal_is_accepted(answer):
    with pytest.raises(ValueError):
        literal(answer)


def test_calls_are_never_executed(tmp_path):
    path = tmp_path / "unexpected"
    with pytest.raises(ValueError):
        literal(f"open({str(path)!r}, 'w')")
    assert not path.exists()


def test_statuses_are_disjoint_and_missing_replies_do_not_count_as_wrong():
    rows = [
        reply("a"),
        reply("b", "True"),
        reply("c", "answer 1"),
        reply("d", "1", CAP, finish_reason="length"),
        reply("e", "1", finish_reason=None),
        {"item_id": "f", "seed": 0, "error": "failure"},
    ]
    result = score(key(*"abcdefg"), {"release": rows, "grpo": []})
    arm = result["arms"]["release"]
    assert arm["graded"] == 5 and arm["correct"] == 1
    assert arm["accuracy"] == 0.2
    for status in ("wrong_literal", "format_error", "cut_off", "abnormal_stop", "failed", "absent"):
        assert arm[status] == 1
    paired = result["paired"]["grpo_vs_release"]
    assert paired["credit"]["interval"] is None and paired["accuracy"]["difference"] is None
    assert paired["accuracy"]["bounds_with_missing"] == pytest.approx([-3 / 7, 6 / 7])


def test_pairwise_overlap_differs_from_common_and_both_correct_subsets():
    replies = {
        "release": [reply("a", "1", 384), reply("b", "2", 200), reply("c", "1", 192)],
        "grpo": [reply("b", "1", 384), reply("a", "1", 192), reply("d", "2", 80)],
        "sft": [reply("a", "1", 256)],
    }
    report = score(key(*"abcd"), replies)
    assert report["common_items"]["grpo"]["graded"] == 1
    assert report["common_items"]["grpo"]["total_tokens"] == 212
    comparison = report["paired"]["grpo_vs_release"]
    assert comparison["both_graded"] == 2 and comparison["second_right_only"] == 1
    assert comparison["second"]["generated_tokens"] == 288
    assert comparison["both_correct"]["second"]["generated_tokens"] == 192
    assert comparison["first_right_only"] == 0 and comparison["accuracy"]["difference"] == 0.5
    assert comparison["credit"]["interval"] == [0.25, 0.5]
    assert comparison["credit"]["difference"] == 0.375
    assert comparison["credit"]["bounds_with_missing"] == [-0.25, 0.25]
    assert comparison["accuracy"]["bounds_with_missing"] == [-0.25, 0.25]
    assert report["paired"]["grpo_vs_sft"]["accuracy"]["interval"] == [0, 0]


@pytest.mark.parametrize(
    "bad",
    [
        [reply("x")],
        [reply("a", seed=1)],
        [reply("a"), reply("a")],
        [reply("a", tokens=-1)],
        [reply("a", tokens=CAP + 1)],
        [reply("a", prompt_tokens=None)],
        [reply("a", tokens=True)],
    ],
)
def test_reject_inconsistent_records(bad):
    with pytest.raises(ValueError):
        score(key("a"), {"grpo": bad})


def test_reject_bad_keys():
    for bad in ([], key("a", "a"), [{"item_id": "a", "expected": "f()"}]):
        with pytest.raises(ValueError):
            score(bad, {"grpo": []})


def test_command_can_grade_two_arms_without_sft(tmp_path, monkeypatch, capsys):
    path = tmp_path / "key.jsonl"
    path.write_text(json.dumps(key("a")[0]) + "\n")
    rows = tmp_path / "replies.jsonl"
    rows.write_text(json.dumps(reply("a")) + "\n")
    monkeypatch.setattr(sys, "argv", ["crux_score", "--key", str(path), "--release", str(rows), "--grpo", str(rows)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert list(result["paired"]) == ["grpo_vs_release"]
    assert result["paired"]["grpo_vs_release"]["credit"]["difference"] == 0
