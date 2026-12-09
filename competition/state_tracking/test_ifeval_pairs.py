"""Exercise the paired audit with synthetic grades only. No IFEval package needed."""

import hashlib
import json

import pytest

from . import ifeval_pairs as pairs
from . import ifeval_panel as panel


@pytest.fixture
def sample(monkeypatch):
    ids = pairs.requests(pairs.IFEVAL, (pairs.ROOT / "inputs.jsonl").read_bytes())
    monkeypatch.setattr(panel, "follows", lambda expected, text: [text.startswith("yes")])
    items = [{"item_id": i, "expected": {"instruction_id_list": ["synthetic:example"]}} for i in ids]

    def arm():
        return [
            {
                "item_id": i,
                "error": None,
                "seed": 0,
                "response": "yes indeed",
                "prompt_tokens": 99,
                "completion_tokens": 33,
                "malformed": False,
                "finish_reason": "stop",
            }
            for i in ids
        ]

    return ids, items, arm(), arm()


def test_cutoffs_mask_normal_losses(sample, tmp_path):
    ids, items, a, b = sample
    for row in a[:3]:
        row.update(response=None, finish_reason="length", completion_tokens=2048)
    for row in b[3:7]:
        row.update(response="no", completion_tokens=9)
    a[7].update(malformed=True, response="yes")
    b[9].update(completion_tokens=20)
    a[8].update(response="no")
    b[8].update(response="no")
    report = panel.readout(items, a, b)
    out = pairs.compare(ids, a, b, report)
    assert out["by_failing_reply"] == {
        "normal": {"gained": 0, "lost": 4, "net": -4},
        "cut_off": {"gained": 3, "lost": 0, "net": 3},
        "malformed": {"gained": 1, "lost": 0, "net": 1},
    }
    assert out["both_met"] == 71 and out["neither_met"] == 1
    assert out["grpo_minus_release"]["difference"] == 0 and out["original_verdict"] == "no loss seen"
    assert out["both_normal"]["pairs"] == 76
    assert out["both_normal"]["visible_words"] == {
        "release_total": 151,
        "grpo_total": 147,
        "shorter": 4,
        "tied": 72,
        "longer": 0,
    }
    assert out["both_normal"]["generated_tokens"]["grpo_total"] == 76 * 33 - 4 * 24 - 13
    assert out["both_normal"]["fewer_tokens_without_fewer_words"] == 1
    assert "indeed" not in json.dumps(out)
    (tmp_path / "inputs.jsonl").write_bytes((pairs.ROOT / "inputs.jsonl").read_bytes())
    (tmp_path / "grader").mkdir()
    hashes = {}
    for arm, rows in zip(pairs.ARMS, (a, b), strict=True):
        path = tmp_path / "grader" / f"{arm}.jsonl"
        data = "".join(json.dumps(r) + "\n" for r in rows).encode()
        path.write_bytes(data)
        hashes[path.name] = hashlib.sha256(data).hexdigest()
    receipt = {
        "pairs": 80,
        "panel": "ifeval-1",
        "inputs_sha256": pairs.IFEVAL.digest,
        "revision": pairs.REVISION,
        "grader_sha256": hashes,
    }
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    # A synthetic one-rule roster is enough for the paired math, but it must
    # fail the full archive check against the registered 121-instruction mix.
    with pytest.raises(ValueError, match="Instruction families"):
        pairs.audit(tmp_path, report)
    for key in ("first", "second"):
        arm = report[key]
        arm.update(instructions_asked=121, instructions_followed=arm["met"] + 41)
        arm["by_family"] = {k: {"asked": n, "followed": n} for k, n in pairs.INSTRUCTIONS.items()}
        arm["by_family"]["keywords"]["followed"] -= 80 - arm["met"]
    assert pairs.audit(tmp_path, report) == out
    report["second"]["instructions_asked"] -= 1
    with pytest.raises(ValueError, match="Instruction totals"):
        pairs.audit(tmp_path, report)
    report["second"]["instructions_asked"] += 1
    (tmp_path / "grader/grpo.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="Changed grading"):
        pairs.audit(tmp_path, report)


@pytest.mark.parametrize(
    ("losses", "expected"), [(3, "no loss seen"), (4, "inconclusive"), (7, "inconclusive"), (8, "harm flagged")]
)
def test_boundaries(sample, losses, expected):
    ids, items, a, b = sample
    for row in b[:losses]:
        row.update(response="no")
    assert pairs.compare(ids, a, b, panel.readout(items, a, b))["original_verdict"] == expected


def test_no_paired_normal_answers(sample):
    ids, items, a, b = sample
    for row in a:
        row.update(response=None, finish_reason="length", completion_tokens=2048)
    result = pairs.compare(ids, a, b, panel.readout(items, a, b))
    assert result["both_normal"]["pairs"] == 0 and result["by_failing_reply"]["cut_off"]["gained"] == 80


@pytest.mark.parametrize(
    "fault",
    ["word", "order", "error", "reasoning", "seed", "prompt", "interval", "duplicate", "winner", "joint", "partial"],
)
def test_reject_inconsistency(sample, fault):
    ids, items, a, b = sample
    a[0].update(response="no")
    b[1].update(response=None, finish_reason="length", completion_tokens=2048)
    report = panel.readout(items, a, b)
    if fault == "word":
        a[2].update(response="yes")
    elif fault == "order":
        a.reverse()
    elif fault == "error":
        b[0].update(error="failed")
    elif fault == "reasoning":
        b[0].update(reasoning="excluded")
    elif fault == "seed":
        a[3].update(seed=False)
    elif fault == "prompt":
        a[2].update(prompt_tokens=100)
    elif fault == "interval":
        report["met_difference"]["interval"] = [-1, 1]
    elif fault == "duplicate":
        report["only_first_met"] *= 2
    elif fault == "winner":
        report["only_first_met"], report["only_second_met"] = report["only_second_met"], report["only_first_met"]
    elif fault == "joint":
        report["only_first_met"] = []
    else:
        report["pairs"] -= 1
    with pytest.raises(ValueError):
        pairs.compare(ids, a, b, report)


@pytest.mark.parametrize("fault", ["family", "shift", "over", "negative", "bool", "sum", "prompts", "none"])
def test_instruction_arithmetic(fault):
    groups = {k: {"asked": n, "followed": n} for k, n in pairs.INSTRUCTIONS.items()}
    given = {
        "by_family": groups,
        "instructions_asked": 121,
        "instructions_followed": 121,
        "met": 80,
        "by_status": {"missed": 0},
    }
    pairs.check_instructions(given)
    if fault == "family":
        groups["other"] = groups.pop("language")
    elif fault == "shift":
        groups["language"]["asked"] += 1
        groups["punctuation"]["asked"] -= 1
    elif fault == "over":
        groups["language"]["followed"] += 1
        groups["punctuation"]["followed"] -= 1
    elif fault == "negative":
        groups["language"]["followed"] = -1
        given["instructions_followed"] -= 5
        given["met"] -= 5
    elif fault == "bool":
        groups["language"]["followed"] = True
        given["instructions_followed"] -= 3
        given["met"] -= 3
    elif fault == "sum":
        given["instructions_followed"] -= 1
    elif fault == "prompts":
        given["met"] -= 1
    else:
        for row in groups.values():
            row["followed"] = 0
        given.update(met=0, instructions_followed=0)
        pairs.check_instructions(given)
        groups["language"]["followed"] = 1
        given["instructions_followed"] = 1
    with pytest.raises(ValueError, match="[Ii]nstruction"):
        pairs.check_instructions(given)
