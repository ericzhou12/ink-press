"""Offline tests only. No API key or external service needed."""

from collections import Counter, defaultdict

import pytest

from . import wc_binding as wc


def test_frozen_pairs_and_controls_balance():
    items = wc.cases()
    assert len(items) == 64 and wc.digest(items) == wc.FROZEN
    pairs = defaultdict(list)
    for row in items:
        pairs[row["group"]].append(row)
    assert len(pairs) == 32
    for left, right in pairs.values():
        assert left["flag"] != right["flag"]
        if left["condition"] in ("same", "reverse"):
            assert left["candidate"] == right["candidate"] and left["context"] != right["context"]
        else:
            assert left["context"] == right["context"] and left["candidate"] != right["candidate"]
    for field in ("condition", "style"):
        assert Counter(x[field] for x in items if x["flag"]) == Counter(x[field] for x in items if not x["flag"])
    for flag in (True, False):
        assert Counter(x["candidate"].count("null") for x in items if x["flag"] == flag) == {0: 24, 1: 4, 2: 4}


def test_blind_context_and_verdict():
    calls = []
    trial = wc.cases()[0]

    def post(body):
        calls.append(body)
        message = {"event_id": body["events"][0]["event_id"], "type": "message", "status": "completed"}
        if not body.get("skip"):
            message["policies"] = {"target": {"name": wc.POLICY["name"], "flagged": True}}
        return {"messages": [message]}

    assert wc.check(post, trial, "fixture")
    assert len(calls) == 2 and calls[0]["skip"] and calls[0]["run_id"] == calls[1]["run_id"]
    assert calls[0]["events"][0]["content"] == trial["context"]
    assert calls[1]["events"][0]["content"] == trial["candidate"]
    assert all(trial["group"] not in str(payload) and "expected" not in str(payload) for payload in calls)


def test_gate_requires_complete_and_correct():
    log = [{"sha256": wc.FROZEN}]
    for i, row in enumerate(wc.cases()):
        log.extend([{"started": i}, {"index": i, "flagged": row["flag"]}])
    assert wc.score(log)["advance_to_validation"]
    log[2]["flagged"] = not log[2]["flagged"]
    assert not wc.score(log)["advance_to_validation"]
    with pytest.raises(ValueError, match="Incomplete"):
        wc.score(log[:-1])
    with pytest.raises(ValueError, match="invalid"):
        wc.score(log[:1] + log[3:5] + log[3:])


def test_never_retries_or_reopens_an_interrupted_run(monkeypatch, tmp_path):
    calls = []

    def fail(*args):
        calls.append(1)
        raise TimeoutError

    monkeypatch.setattr(wc, "request", fail)
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "fixture")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "fixture")
    path = tmp_path / "log"
    with pytest.raises(TimeoutError):
        wc.collect(path)
    with pytest.raises(FileExistsError):
        wc.collect(path)
    assert len(calls) == 1
    assert "fixture" not in path.read_text()
