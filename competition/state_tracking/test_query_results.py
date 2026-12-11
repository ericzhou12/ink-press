"""Recompute the query-switch comparisons from recorded measurements without a GPU."""

import hashlib
import json
from pathlib import Path

from . import query_position as position
from . import query_readout as audit
from . import query_switch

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
