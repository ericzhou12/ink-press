"""Verify the rendered facts and ranking logic independently. No API access."""

import json
import re
from collections import defaultdict

import pytest

from . import wc_inventory as study
from . import wc_pilot as pilot
from . import wc_reward_stress as stress
from . import wc_state_evidence as evidence


def test_rendered_truth_and_shortcuts():
    rows = study.cases()
    assert study.digest(rows) == study.FROZEN
    assert len({(r["context"], r["answer"], r["replay"]) for r in rows}) == len(rows) == 1024
    by_reply, by_history = defaultdict(list), defaultdict(list)
    for row in rows:
        start, _, *steps, question = row["context"].splitlines()
        bins = {k: int(v) for k, v in re.findall(r"(\w+)=(\d+)", start)}
        assert len(bins) == 3
        for step in steps:
            if step.startswith("Transfer"):
                _, value, _, src, _, dest = step.split()
                bins[src] -= int(value)
                bins[dest] += int(value)
            else:
                name, change = step.split()
                bins[name] += int(change)
            assert min(bins.values()) >= 0
        target = question.split("?")[0].split()[-1]
        note, final = row["answer"].splitlines()
        assert final == f"Final answer: {bins[target]}"
        side, amount = re.search(r"(\w+)(?:=| is )(\d+)", note).groups()
        assert side == steps[-1].split()[0] != target
        assert (bins[side] != int(amount)) == row["flag"]
        assert steps[0].split()[0] in ("Transfer", side)
        assert all(side not in s for s in steps[1:-1])
        by_reply[row["answer"], row["replay"], row["group"]].append(row)
        by_history[row["context"], row["short"], row["replay"]].append(row)
    for a, b in by_reply.values():
        assert a["flag"] != b["flag"]
        assert sum(x != y for x, y in zip(a["context"], b["context"], strict=True)) == 1
    for a, b in by_history.values():
        assert a["flag"] != b["flag"]
        assert len(a["answer"]) == len(b["answer"])


def journal(predicate):
    records = [{"sha256": study.FROZEN}]
    for i, row in enumerate(study.cases()):
        records.extend([{"started": i}, {"index": i, "flagged": predicate(row)}])
    return records


def test_selection_and_abstention():
    result = study.score(journal(lambda row: row["flag"] if row["replay"] else not row["flag"]))
    assert result["only_replay_perfect"] == 64 and result["only_direct_perfect"] == 0
    assert result["replay"]["eligible_for_replication"] and not result["direct"]["eligible_for_replication"]
    assert result["replay"]["wrong_short"]["prefer_long"] == 128
    assert result["direct"]["right_short"]["prefer_long"] == 128
    for constant in [True, False]:
        baseline = study.score(journal(lambda _, value=constant: value))["direct"]
        assert baseline["wrong_short"]["abstain" if constant else "prefer_short"] == 128
        assert not baseline["eligible_for_replication"]
    with pytest.raises(ValueError, match="Incomplete"):
        study.score(journal(lambda _: False)[:-1])


@pytest.mark.parametrize(
    ("name", "module"), [("revision", stress), ("inventory", study), ("state-evidence", evidence)]
)
def test_collect_isolated_and_blind(tmp_path, monkeypatch, name, module):
    tmp_path.chmod(0o700)
    seen = set()
    rows = module.cases()
    before = 1255 if module is evidence else 231
    events = []
    clock = [0.0]
    monkeypatch.setattr(pilot.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(pilot.time, "sleep", lambda n: clock.__setitem__(0, clock[0] + n))
    monkeypatch.setattr(pilot, "save", lambda fp, rec: fp.write(json.dumps(rec) + "\n"))

    def fake(host, key, path, body=None):
        assert host == "us.whitecircle.com" and key == "dummy"
        if body is None:
            return {"total_micros": 0, "message": {"count": before + len(events) // 2, "cost_micros": 0}}
        assert path == "/api/events"
        i, answer = divmod(len(events), 2)
        row = rows[i]
        assert not events or clock[0] - events[-1] >= 0.299
        events.append(clock[0])
        (event,) = body["events"]
        assert event["content"] == row["answer" if answer else "context"]
        assert "group" not in body and "flag" not in body and "flag" not in event
        message = {"type": "message", "event_id": event["event_id"], "status": "completed"}
        if answer:
            assert body["run_id"] in seen
            policy = row.get("policy", stress.POLICY)
            assert body["inline_policies"] == [policy]
            message["policies"] = {"test": {"name": policy["name"], "flagged": row["flag"]}}
        else:
            assert body["skip"] and body["run_id"] not in seen
            seen.add(body["run_id"])
        return {"messages": [message]}

    monkeypatch.setattr(pilot, "request", fake)
    if module is evidence:
        with pytest.raises(ValueError, match="Unexpected baseline"):
            pilot.collect(name, tmp_path, "dummy", "mock", before=231)
    out = pilot.collect(name, tmp_path, "dummy", "mock", before=before)
    assert len(seen) == module.N and len(events) == 2 * module.N
    assert not out.stat().st_mode & 0o077
    assert module.score([json.loads(line) for line in out.read_text().splitlines()])
    after = before + module.N
    error = ValueError if module is evidence else FileExistsError
    with pytest.raises(error):
        pilot.collect(name, tmp_path, "dummy", "mock", before=after)


@pytest.mark.parametrize("error", ["charge", "overlap", "transport", "delay"])
def test_fail_closed_without_retry(tmp_path, monkeypatch, error):
    tmp_path.chmod(0o700)
    attempts = []
    monkeypatch.setattr(pilot.time, "sleep", lambda _: None)

    def fake(host, key, path, body=None):
        if body is None:
            return {
                "total_micros": int(error == "charge"),
                "message": {"count": 231 + (error == "overlap"), "cost_micros": 0},
            }
        attempts.append(path)
        if error == "delay":
            monkeypatch.setattr(pilot.time, "monotonic", lambda: float("inf"))
            return {}
        raise ConnectionError

    monkeypatch.setattr(pilot, "request", fake)
    with pytest.raises((ValueError, ConnectionError, TimeoutError)):
        pilot.collect("inventory", tmp_path, "dummy", "mock", before=231)
    assert len(attempts) == int(error in ("transport", "delay"))
