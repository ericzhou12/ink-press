"""Recompute the query-switch comparisons from recorded measurements without a GPU."""

import hashlib
import json
from pathlib import Path

from . import machine, query_switch
from . import query_position as position
from . import query_readout as audit

ROOT = Path(__file__).parent / "results" / "query-switch-1"


def test_replay_query_switch():
    blob = (ROOT / "receipts.json").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == "7713d0661cbeb69029b73020a7f507e90c9499403379d595b7a4a86c8e0c13cb"
    for record, prompts in zip(json.loads(blob), query_switch.panels(), strict=True):
        assert record["inputs_sha256"] == hashlib.sha256(prompts).hexdigest()
        assert record["revision"] == audit.REVISION
        assert not record["review_flags"] and record["pairs"] == 12

    rows = [json.loads(line) for line in (ROOT / "measurements.jsonl").read_text().splitlines()]
    for row, question in zip(rows, query_switch.build(), strict=True):
        assert all(row[key] == question[key] for key in ("block", "order", "depth", "position", "item_id"))
        for arm in audit.ARMS:
            assert set(row[arm]) == {"right", "alternate", "cutoff", "malformed", "tokens"}
            assert 0 < row[arm]["tokens"] <= 768
            assert not (row[arm]["right"] and row[arm]["alternate"])
    assert position.diagnose(rows) == json.loads((ROOT / "position.json").read_bytes())
    result = json.loads((ROOT / "readout.json").read_bytes())
    pairs = audit.group(rows, ("block", "order"))
    blocks = audit.group(rows, ("block",))
    assert result["solved_pairs"] == audit.paired(pairs)
    assert result["all_four"] == audit.paired(blocks)
    assert result["bootstrap_95"] == audit.bootstrap(blocks)
    assert result["supports_sample_criterion"] == position.omission(rows)["supports_sample_criterion"]
    for arm in audit.ARMS:
        # With at least one correct in each pair, a repeated answer must be the alternate.
        assert all(any(r[arm]["right"] for r in pair) for pair in pairs)
        assert result["same_normal_answer"][arm] == sum(r[arm]["alternate"] for r in rows)
    joint = [r for r in rows if all(r[a]["right"] for a in audit.ARMS)]
    assert result["all"] == audit.totals(rows)
    assert result["first"] == audit.totals([r for r in rows if r["position"] == 1])
    assert result["later"] == audit.totals([r for r in rows if r["position"] != 1])
    assert result["joint_success"] == audit.totals(joint)
    assert result["later_joint_success"] == audit.totals([r for r in joint if r["position"] != 1])
    for key in ("depth", "position"):
        for value in {r[key] for r in rows}:
            assert result[key][str(value)] == audit.totals([r for r in rows if r[key] == value])


def test_report_example_replays_the_only_error_and_its_reordered_twin():
    example = json.loads((ROOT / "example.json").read_text())
    roster = {r["item_id"]: r for r in query_switch.build()}
    measurements = {r["item_id"]: r for r in map(json.loads, (ROOT / "measurements.jsonl").read_text().splitlines())}
    # A policy returning the final count of the first bin would fail on every later target.
    for item in roster.values():
        program = item["program"]
        first = next(iter(program["start"]))
        final = machine.run(program["start"], program["operations"])
        assert (final[first] == int(item["expected"])) == (item["position"] == 1)
    errors = [(k, a) for k, r in measurements.items() for a in audit.ARMS if not r[a]["right"]]
    assert errors == [(example["replies"]["first"]["item_id"], "grpo")]
    assert example["target"] == "fjord" and example["block"] == 12
    for label, index in (("first", 1), ("third", 3)):
        answer = example["replies"][label]
        item = roster[answer["item_id"]]
        assert item["block"] == example["block"] and item["query"] == example["target"]
        assert item["position"] == index
        program = item["program"]
        assert machine.depends_on(program["operations"], "fjord") == [9, 10]
        states = {str(i): machine.run(program["start"], program["operations"][:i]) for i in range(9, 13)}
        assert example["state"] == states
        for arm in audit.ARMS:
            assert (answer[arm] == states["12"]["fjord"]) == measurements[answer["item_id"]][arm]["right"]
    assert example["replies"]["first"]["grpo"] == example["state"]["12"]["krill"]
