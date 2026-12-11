"""Check the six blind shards and the finite execution plan locally."""

import json

import pytest

from . import panel_worker, query_switch


def test_matched_inputs():
    seen = set()
    parts = panel_worker.QUERY_SWITCH
    assert len(parts) == 6
    for panel, data in zip(parts, query_switch.panels(), strict=True):
        ids = panel_worker.requests(panel, data)
        assert len(ids) == panel.count == 12
        assert not seen.intersection(ids)
        seen.update(ids)
        assert panel.timeout == 2480 and panel.cap == 768
        for line in data.splitlines():
            assert set(json.loads(line)) == {"item_id", "messages"}
        commands = panel_worker.job(panel, "c" * 40)["commands"]
        assert list(commands) == ["release", "grpo"]
        for arm, command in commands.items():
            assert command[command.index("--max-tokens") + 1] == "768"
            assert ("--adapter" in command) == (arm == "grpo")
        with pytest.raises(ValueError, match="Unregistered"):
            panel_worker.requests(panel, data + b"\n")
    assert len(seen) == 72
