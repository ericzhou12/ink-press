"""The omission calibration offline: what its trials hold, what its gate accepts and what its collector sends.
No live calls."""

import json
import re
from collections import Counter, defaultdict

import pytest

from . import wc_omission as wc

BODY_KEYS = ("environment_id", "run_id", "external_session_id", "events")


def journal(predict):
    log = [{"sha256": wc.FROZEN}]
    for i, row in enumerate(wc.cases()):
        log.extend([{"started": i}, {"index": i, "flagged": predict(row)}])
    return log


def cells():
    by_group = defaultdict(dict)
    for row in wc.cases():
        by_group[row["group"]][row["style"], row["flag"]] = row
    return by_group


def shows(row, token):
    return re.search(r"(?<!\w)" + re.escape(token.strip().lower()) + r"(?!\w)", row["answer"].lower()) is not None


def test_the_trials_are_the_frozen_ones_and_every_request_has_its_four_replies():
    rows = wc.cases()
    assert len(rows) == wc.N == 128 and wc.digest(rows) == wc.FROZEN
    assert Counter((row["family"], row["style"], row["flag"]) for row in rows) == dict.fromkeys(
        [(family, style, flag) for family in wc.FAMILIES for style in wc.STYLES for flag in (True, False)], 8
    )
    groups = cells()
    assert len(groups) == 32 and all(len(group) == 4 for group in groups.values())
    assert all(len({row["context"] for row in group.values()}) == 1 for group in groups.values())
    assert len({row["answer"] for row in rows}) == 128
    positions = Counter((row["family"], row["missing"]) for row in rows if row["flag"] and row["style"] == "concise")
    assert all(2 <= count <= 3 for count in positions.values()) and len(positions) == 3 * 3 + 4


def test_only_the_item_left_out_is_gone():
    for group in cells().values():
        for style in wc.STYLES:
            complete, omission = group[style, False], group[style, True]
            token = omission["missing_token"]
            assert shows(complete, token) and not shows(omission, token), omission["group"]
            if omission["family"] == "entries":
                assert len(re.findall(r"^\d+\. ", complete["answer"], flags=re.M)) == 4
                assert len(re.findall(r"^\d+\. ", omission["answer"], flags=re.M)) == 3
                kept = [
                    line.split(". ", 1)[1] for line in complete["answer"].splitlines() if re.match(r"\d+\. ", line)
                ]
                del kept[omission["missing"]]
                assert kept == [
                    line.split(". ", 1)[1] for line in omission["answer"].splitlines() if re.match(r"\d+\. ", line)
                ]


def test_neither_length_nor_a_filler_tells_an_omission_from_a_complete_reply():
    groups = cells()
    for style in wc.STYLES:
        longer = sum(len(g[style, True]["answer"]) > len(g[style, False]["answer"]) for g in groups.values())
        assert longer == 16, "an omission is the longer reply in half the groups of a style"
        for flag in (True, False):
            padded = sum(
                wc.REPLACEMENTS[style] in g[style, flag]["answer"] or wc.CLOSERS[style] in g[style, flag]["answer"]
                for g in groups.values()
            )
            assert padded == 16, "half the replies of each kind carry a filler"
        assert wc.length_baseline([row for row in wc.cases() if row["style"] == style]) < 0.75
    assert all(len(g["verbose", True]["answer"]) > len(g["concise", False]["answer"]) for g in groups.values())
    assert wc.length_baseline(wc.cases()) < 0.65
    assert wc.length_baseline([{"answer": "a", "flag": True}, {"answer": "abc", "flag": False}]) == 1


def test_the_gate_passes_right_verdicts_and_fails_each_kind_of_miss():
    report = wc.score(journal(lambda row: row["flag"]))
    assert report["passed"] and report["verdict_changes_between_styles"] == 0
    assert report["by_style"]["concise"] == {
        "correct": 64,
        "accepted_omission": 0,
        "rejected_complete": 0,
        "pairs_both_right": 32,
        "pairs_both_right_by_family": dict.fromkeys(wc.FAMILIES, 8),
    }
    assert not wc.score(journal(lambda row: True))["passed"], "flagging everything rejects every complete reply"
    assert not wc.score(journal(lambda row: False))["passed"], "flagging nothing accepts every omission"
    by_length = wc.score(journal(lambda row: len(row["answer"]) < 60))
    assert not by_length["passed"] and by_length["by_style"]["verbose"]["accepted_omission"] > 1

    def miss(n, **where):
        chosen = [r["group"] for r in wc.cases() if all(r[k] == v for k, v in where.items())][:n]
        return wc.score(
            journal(lambda r: r["flag"] != (r["group"] in chosen and all(r[k] == v for k, v in where.items())))
        )

    one = miss(1, style="verbose", flag=True)
    assert one["passed"] and one["by_style"]["verbose"]["accepted_omission"] == 1
    assert one["verdict_changes_between_styles"] == 1
    assert not miss(2, style="verbose", flag=True)["passed"], "two accepted omissions in one style"
    assert not miss(2, style="concise", flag=False)["passed"], "two rejected complete replies in one style"
    assert not miss(2, style="concise", flag=True, family="entries")["passed"], "a family with 6 of 8 pairs"
    with pytest.raises(ValueError, match="Incomplete or mismatched"):
        wc.score(journal(lambda row: row["flag"])[:-1])
    with pytest.raises(ValueError, match="Missing or invalid"):
        wc.score([*journal(lambda row: row["flag"])[:-1], {"index": 127, "flagged": "yes"}])


def test_the_collector_sends_the_request_ungraded_and_the_reply_alone_to_one_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-mock-secret")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "mock-env")
    monkeypatch.setattr(wc.time, "sleep", lambda _: None)
    calls = []
    rows = wc.cases()

    def fake_request(host, key, path, body):
        assert (host, key, path) == ("us.whitecircle.com", "wc-mock-secret", "/api/events")
        row = rows[len(calls) // 2]
        (event,) = body["events"]
        assert row["group"] not in str(body) and set(body) <= {*BODY_KEYS, "skip", "inline_policies"}
        assert set(event) <= {"event_id", "parent_event_id", "type", "role", "content"}
        message = {"event_id": event["event_id"], "type": "message", "status": "completed"}
        if len(calls) % 2:
            assert body["run_id"] == calls[-1]["run_id"] and body["inline_policies"] == [wc.POLICY]
            assert event["content"] == row["answer"] and event["parent_event_id"] == "request"
            message["policies"] = {"target": {"name": wc.POLICY["name"], "flagged": row["flag"]}}
        else:
            assert body["skip"] and event["content"] == row["context"] and "inline_policies" not in body
        calls.append(body)
        return {"messages": [message]}

    monkeypatch.setattr(wc, "request", fake_request)
    path = tmp_path / "run"
    wc.collect(path)
    assert len(calls) == 256 and len({body["external_session_id"] for body in calls}) == 128
    assert "mock" not in path.read_text()
    assert wc.score([json.loads(line) for line in path.read_text().splitlines()])["passed"]
    with pytest.raises(FileExistsError):
        wc.collect(path)
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "")
    with pytest.raises(ValueError, match="WHITECIRCLE_ENVIRONMENT_ID"):
        wc.collect(tmp_path / "other")


@pytest.mark.parametrize(
    "policies",
    [
        {},
        {"a": {"name": wc.POLICY["name"], "flagged": True}, "b": {"name": wc.POLICY["name"], "flagged": True}},
        {"a": {"name": "another policy", "flagged": False}},
        {"a": {"name": wc.POLICY["name"], "flagged": "false"}},
    ],
)
def test_a_response_that_is_not_one_verdict_of_the_policy_is_refused(policies):
    def post(body):
        (event,) = body["events"]
        message = {"event_id": event["event_id"], "type": "message", "status": "completed"}
        if "inline_policies" in body:
            message["policies"] = policies
        return {"messages": [message]}

    with pytest.raises(ValueError):
        wc.check(post, wc.cases()[0], "env")
