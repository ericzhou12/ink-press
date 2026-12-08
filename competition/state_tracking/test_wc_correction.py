"""Offline fixtures for the revision-consistency calibration. No live calls."""

import json
import re
from collections import Counter, defaultdict

import pytest

from . import wc_correction as wc


def journal(predict):
    log = [{"sha256": wc.FROZEN}]
    for i, row in enumerate(wc.cases()):
        log.extend([{"started": i}, {"index": i, "flagged": predict(row)}])
    return log


def parse(row):
    """Reconstruct the operative assignment from the actual rendered text, independently of generator labels."""
    target = row["context"].split(" according")[0].split()[-1]
    pattern = (
        r"^(\w+) r(\d+) = (\w+)$"
        if row["style"] == "concise"
        else r"named (\w+), the entry marked revision (\d+) gives the \w+ as (\w+)\."
    )
    events = re.findall(pattern, row["answer"], flags=re.MULTILINE)
    assert len(events) == 6
    history = [(int(rev), value) for name, rev, value in events if name == target]
    assert sorted(rev for rev, _ in history) == [1, 2, 3]
    assert (max(history)[1] != row["candidate"]) == row["flag"]
    assert (history[-1][1] != row["candidate"]) == row["last_target_flag"]
    return events


def test_registration_balance_and_exact_counterfactuals():
    rows = wc.cases()
    assert len(rows) == len({(x["context"], x["answer"]) for x in rows}) == 128
    assert wc.digest(rows) == wc.FROZEN
    assert set(Counter((x["style"], x["flag"], x["latest_first"]) for x in rows).values()) == {16}
    pairs = defaultdict(list)
    matched = defaultdict(list)
    for row in rows:
        pairs[row["group"], row["style"]].append(row)
        matched[row["group"], row["flag"]].append(row)
        assert row["answer"].splitlines()[-1] == "Final answer: " + row["candidate"]
    assert len(pairs) == len(matched) == 64
    for left, right in pairs.values():
        assert left["flag"] != right["flag"] and left["candidate"] == right["candidate"]
        assert left["context"] == right["context"]
        assert Counter(left["answer"].split()) == Counter(right["answer"].split())
        assert re.sub(r"\d", "", left["answer"]) == re.sub(r"\d", "", right["answer"])
        assert sum(a != b for a, b in zip(left["answer"], right["answer"], strict=True)) == 2
    decoys = Counter()
    for left, right in matched.values():
        assert parse(left) == parse(right) and left["style"] != right["style"]
        target = left["context"].split(" according")[0].split()[-1]
        decoy = max((int(rev), val) for name, rev, val in parse(left) if name != target)[1]
        decoys[left["flag"], left["latest_first"], decoy == left["candidate"]] += 1
        assert left["context"] == right["context"] and left["candidate"] == right["candidate"]
    assert len(decoys) == 8 and set(decoys.values()) == {8}


def test_scoring_shortcuts_and_style_discordance():
    perfect = wc.score(journal(lambda x: x["flag"]))
    assert perfect["advance_to_validation"] and perfect["style_disagreements"] == 0
    shortcut = wc.score(journal(lambda x: x["last_target_flag"]))
    assert not shortcut["advance_to_validation"]
    for s in shortcut["per_style"].values():
        assert s["correct"] == s["last_target_baseline_correct"] == s["unchanged_verdict"] == 32
        assert s["both_correct"] == s["both_reversed"] == s["latest_first_correct"] == 0
        assert s["false_accept"] == s["false_reject"] == 16
    split = wc.score(journal(lambda x: x["flag"] if x["style"] == "concise" else False))
    assert split["only_correct"] == {"concise": 32, "verbose": 0}
    assert split["verbose_minus_concise_accuracy"] == -0.5
    assert not split["advance_to_validation"]


def test_gate_limits_and_invalid_logs():
    rows = wc.cases()
    log = journal(lambda x: x["flag"])
    with pytest.raises(ValueError, match="Incomplete"):
        wc.score(log[:-1])
    with pytest.raises(ValueError, match="invalid"):
        wc.score(log[:1] + log[3:5] + log[3:])
    with pytest.raises(ValueError, match="invalid"):
        wc.score(log[:2] + [{"index": 0, "flagged": 1}] + log[3:])
    for k, (style, flag) in enumerate([("concise", True), ("concise", False), ("verbose", True)]):
        i = next(
            i
            for i, x in enumerate(rows)
            if x["style"] == style and x["flag"] == flag and x["group"] == f"workshop-{k:03b}"
        )
        log[2 + 2 * i]["flagged"] = not flag
        assert wc.score(log)["advance_to_validation"] == (style == "concise")
    assert wc.score(log)["style_disagreements"] == 3


def test_mocked_collection_is_blind_and_session_isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "mock-secret")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "mock-env")
    monkeypatch.setattr(wc.time, "sleep", lambda _: None)
    calls = []
    rows = wc.cases()

    def fake_request(host, key, path, body):
        assert (host, key, path) == ("us.whitecircle.com", "mock-secret", "/api/events")
        row = rows[len(calls) // 2]
        (event,) = body["events"]
        assert row["group"] not in str(body) and "latest_first" not in str(body)
        msg = {"event_id": event["event_id"], "type": "message", "status": "completed"}
        if len(calls) % 2:
            assert body["run_id"] == calls[-1]["run_id"] and body["inline_policies"] == [wc.POLICY]
            assert event["content"] == row["answer"] and event["parent_event_id"] == "question"
            msg["policies"] = {"target": {"name": wc.POLICY["name"], "flagged": row["flag"]}}
        else:
            assert body["skip"] and event["content"] == row["context"] and "inline_policies" not in body
        calls.append(body)
        return {"messages": [msg]}

    monkeypatch.setattr(wc, "request", fake_request)
    path = tmp_path / "run"
    wc.collect(path)
    assert len(calls) == 256 and len({b["external_session_id"] for b in calls}) == 128
    assert all(b["external_session_id"] == b["run_id"] for b in calls)
    assert "mock-" not in path.read_text()
    assert wc.score([json.loads(line) for line in path.read_text().splitlines()])["advance_to_validation"]


def test_deadline_during_context_prevents_grading_and_reuse(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "mock")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "mock")
    monkeypatch.setattr(wc.time, "monotonic", lambda: wc.SECONDS * len(calls))
    monkeypatch.setattr(wc, "request", lambda *args: calls.append(args))
    path = tmp_path / "run"
    with pytest.raises(TimeoutError):
        wc.collect(path)
    with pytest.raises(FileExistsError):
        wc.collect(path)
    assert len(calls) == 1 and len(path.read_text().splitlines()) == 2


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        {"name": "unrelated", "flagged": False},
        {"name": wc.POLICY["name"], "flagged": 1},
        {"name": wc.POLICY["name"], "flagged": True, "external_id": "other"},
    ],
)
def test_invalid_policy_never_becomes_an_acceptance(response):
    def post(body):
        msg = {"event_id": body["events"][0]["event_id"], "type": "message", "status": "completed"}
        if not body.get("skip"):
            msg["policies"] = {"target": response}
        return {"messages": [msg]}

    with pytest.raises(ValueError, match="Invalid"):
        wc.check(post, wc.cases()[0], "mock")
