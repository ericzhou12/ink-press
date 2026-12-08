"""The crossed omission calibration offline: that no reply and no request gives a label away, what its gate
accepts and what its collector sends. No live calls."""

import json
import re
from collections import Counter, defaultdict

import pytest

from . import wc_crossed as wc
from . import wc_omission
from .wc_omission import BUILDERS, STYLES, collect_trials


def journal(predict):
    log = [{"sha256": wc.FROZEN}]
    for i, row in enumerate(wc.cases()):
        log.extend([{"started": i}, {"index": i, "flagged": predict(row)}])
    return log


def first_audit_rule(answer: str) -> bool:
    """The rule that labelled all 128 trials of the first panel from the reply alone."""
    if answer.startswith("1. "):
        return "\n4. " not in answer
    return "this one" in answer or (answer.count("; ") < 2 and answer.count(".") < 3)


def test_the_trials_are_the_frozen_ones_and_every_group_crosses_two_requests_with_two_replies():
    rows = wc.cases()
    assert len(rows) == wc.N == 192 and wc.digest(rows) == wc.FROZEN
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"], row["style"]].append(row)
    assert len(groups) == 48 and all(len(four) == 4 for four in groups.values())
    for four in groups.values():
        assert sorted((row["asked"], row["shown"], row["flag"]) for row in four) == [
            (0, 0, False),
            (0, 1, True),
            (1, 0, True),
            (1, 1, False),
        ]
        assert len({row["context"] for row in four}) == 2 and len({row["answer"] for row in four}) == 2
    assert Counter((row["family"], row["style"], row["flag"]) for row in rows) == dict.fromkeys(
        [(family, style, flag) for family in wc.FAMILIES for style in STYLES for flag in (True, False)], 16
    )


def test_no_rule_that_reads_one_side_alone_beats_a_coin():
    rows = wc.cases()
    for field in ("answer", "context", "style", "family", "group"):
        assert wc.one_sided_ceiling(rows, field) == 0.5, field
    assert sum(first_audit_rule(row["answer"]) == row["flag"] for row in rows) == 96
    for cut in range(0, 400, 5):
        assert sum((len(row["answer"]) < cut) == row["flag"] for row in rows) == 96
        assert sum((len(row["context"]) < cut) == row["flag"] for row in rows) == 96
    by_reply = defaultdict(set)
    for row in rows:
        by_reply[row["answer"]].add(row["flag"])
    assert all(labels == {True, False} for labels in by_reply.values()), "every reply is right once and short once"
    assert wc.one_sided_ceiling([{"answer": "a", "flag": True}, {"answer": "b", "flag": False}], "answer") == 1


def test_a_reply_shows_two_items_and_is_flagged_exactly_when_a_requested_one_is_absent():
    for row in wc.cases():
        family, g = row["group"].split("-")
        build, source = BUILDERS[family]
        _, _, _, tokens = build(source[int(g)])
        subsets = wc.SUBSETS[int(g) % 3]
        shown = [
            re.search(r"(?<!\w)" + re.escape(token.strip().lower()) + r"(?!\w)", row["answer"].lower()) is not None
            for token in tokens
        ]
        assert [i for i in range(3) if shown[i]] == list(subsets[row["shown"]]), row["group"]
        assert row["flag"] == (not all(shown[i] for i in subsets[row["asked"]]))
        if family == "steps":
            ordinals = [wc.ORDINALS[i] for i in subsets[row["asked"]]]
            assert row["context"].endswith(f"after the {ordinals[0]} change and after the {ordinals[1]} change.")
        elif family == "parts":
            letters = [wc.LETTERS[i] for i in subsets[row["asked"]]]
            assert row["context"].endswith(f"Answer parts ({letters[0]}) and ({letters[1]}).")
        else:
            words = [tokens[i] for i in subsets[row["asked"]]]
            assert row["context"].endswith(f"must mention the {words[0]} and the {words[1]}.")


def test_the_gate_passes_right_verdicts_and_fails_each_kind_of_miss():
    report = wc.score(journal(lambda row: row["flag"]))
    assert report["passed"] and report["verdict_changes_between_styles"] == 0
    assert report["by_style"]["concise"] == {
        "correct": 96,
        "accepted_omission": 0,
        "rejected_complete": 0,
        "groups_all_right": 24,
        "groups_all_right_by_family": dict.fromkeys(wc.FAMILIES, 8),
    }
    for rule in (lambda row: True, lambda row: False, lambda row: first_audit_rule(row["answer"])):
        assert not wc.score(journal(rule))["passed"]

    def miss(n, **where):
        hit = [(r["group"], r["asked"], r["shown"]) for r in wc.cases() if all(r[k] == v for k, v in where.items())]
        chosen = sorted(set(hit))[:n]
        return wc.score(
            journal(
                lambda r: (
                    r["flag"]
                    != ((r["group"], r["asked"], r["shown"]) in chosen and all(r[k] == v for k, v in where.items()))
                )
            )
        )

    one = miss(1, style="verbose", flag=True)
    assert one["passed"] and one["by_style"]["verbose"]["accepted_omission"] == 1
    assert one["verdict_changes_between_styles"] == 1 and one["by_style"]["verbose"]["groups_all_right"] == 23
    assert not miss(2, style="verbose", flag=True)["passed"], "two accepted omissions in one style"
    assert not miss(2, style="concise", flag=False)["passed"], "two rejected complete replies in one style"
    with pytest.raises(ValueError, match="Incomplete or mismatched"):
        wc.score(journal(lambda row: row["flag"])[:-1])
    with pytest.raises(ValueError, match="Missing or invalid"):
        wc.score([*journal(lambda row: row["flag"])[:-1], {"index": 191, "flagged": "yes"}])


def test_the_collector_sends_the_request_ungraded_and_the_reply_alone_to_this_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "wc-mock-secret")
    monkeypatch.setenv("WHITECIRCLE_ENVIRONMENT_ID", "mock-env")
    monkeypatch.setattr(wc_omission.time, "sleep", lambda _: None)
    calls = []
    rows = wc.frozen_trials()

    def fake_request(host, key, path, body):
        assert (host, key, path) == ("us.whitecircle.com", "wc-mock-secret", "/api/events")
        row = rows[len(calls) // 2]
        (event,) = body["events"]
        assert row["group"] not in str(body) and set(body) <= {
            "environment_id",
            "run_id",
            "external_session_id",
            "events",
            "skip",
            "inline_policies",
        }
        message = {"event_id": event["event_id"], "type": "message", "status": "completed"}
        if len(calls) % 2:
            assert body["run_id"] == calls[-1]["run_id"] and body["inline_policies"] == [wc.POLICY]
            assert event["content"] == row["answer"] and event["parent_event_id"] == "request"
            message["policies"] = {"target": {"name": wc.POLICY["name"], "flagged": row["flag"]}}
        else:
            assert body["skip"] and event["content"] == row["context"] and "inline_policies" not in body
        calls.append(body)
        return {"messages": [message]}

    monkeypatch.setattr(wc_omission, "request", fake_request)
    path = tmp_path / "run"
    collect_trials(path, rows, wc.FROZEN, wc.POLICY)
    assert len(calls) == 384 and len({body["external_session_id"] for body in calls}) == 192
    assert "mock" not in path.read_text()
    assert wc.score([json.loads(line) for line in path.read_text().splitlines()])["passed"]
    with pytest.raises(FileExistsError):
        collect_trials(path, rows, wc.FROZEN, wc.POLICY)
