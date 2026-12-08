"""Check the two examples and the boundary between recorded answers and the reference replay."""

import json

import pytest

from . import inventory_replay as replay


def test_replay_exports_only_selected_fields_and_matches_the_archive():
    html = replay.render()
    payload = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    first, second = json.loads(payload)
    for row in (first, second):
        assert set(row) == {"id", "prompt", "query", "states", "relevant", "answers"}
    assert (first["id"], first["query"], first["relevant"]) == (replay.DEV_ID, "juniper", [11])
    assert len(first["states"]) == 13
    assert [s["juniper"] for s in first["states"][-3:]] == [25, 26, 26]
    assert first["answers"] == [{"answer": "26", "tokens": 330}, {"answer": "26", "tokens": 226}]
    assert (second["id"], second["query"]) == (replay.LONG_ID, "cobalt")
    assert len(second["states"]) == 25
    assert second["relevant"] == [3, 5, 8, 9, 14, 15, 20, 24]
    assert second["states"][19]["amber"] == second["states"][20]["cobalt"] == 20
    assert second["states"][-1]["cobalt"] == 12
    assert second["answers"] == [{"answer": "12", "tokens": 777}, {"answer": "15", "tokens": 345}]


def test_rejects_changed_archive(tmp_path):
    path = tmp_path / "example.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match="Archive changed"):
        replay.read_rows(path, "0" * 64)


def test_embedded_data_cannot_end_script(monkeypatch):
    monkeypatch.setattr(replay, "examples", lambda: ["</script><script>unexpected"])
    assert "</script><script>unexpected" not in replay.render()
