"""The Space's files: what the replay data holds and that the page asks for nothing it does not ship."""

import json
import re

import pytest

from . import space_article
from .space_demo import ARMS, IMAGES, PAGE, build, questions, summary


def test_the_replay_data_is_every_recorded_reply_and_adds_up_to_the_audit():
    rows = questions()
    assert len(rows) == 60 and {row["depth"] for row in rows} == {1, 2, 4, 6, 8, 10}
    assert all(set(row["replies"]) == {"0", "1", "2"} for row in rows)
    replies = [reply for row in rows for by_arm in row["replies"].values() for reply in by_arm.items()]
    assert len(replies) == 360
    headline = summary()
    assert (headline["release"]["right"], headline["adapter"]["right"]) == (177, 179)
    for arm in ARMS:
        mine = [reply for name, reply in replies if name == arm]
        assert sum(reply["right"] for reply in mine) == headline[arm]["right"]
        assert sum(reply["tokens"] for reply in mine) / 180 == pytest.approx(headline[arm]["tokens"])
        assert sum(reply["seconds"] for reply in mine) / 180 == pytest.approx(headline[arm]["seconds"])
        assert all(not (reply["right"] and reply["cut_off"]) for reply in mine)
    fields = {"answer", "right", "cut_off", "tokens", "seconds", "reasoning"}
    assert all(set(reply) == fields for _, reply in replies)


def test_the_built_folder_holds_the_page_its_data_and_its_figures(tmp_path):
    out = tmp_path / "space"
    build(out)
    assert {path.name for path in out.iterdir()} == {*PAGE, *IMAGES, "data.json"}
    data = json.loads((out / "data.json").read_text())
    assert data["cap"] == 768 and len(data["questions"]) == 60
    page = (out / "index.html").read_text()
    asked = set(re.findall(r'(?:src|href)="([^"#]+)"', page)) | set(re.findall(r'fetch\("([^"]+)"\)', page))
    assert asked == {*IMAGES, "data.json"}, "the page loads only files the Space ships"
    assert "http://" not in page and "https://" not in page
    front = (out / "README.md").read_text().split("---")[1]
    assert "sdk: static" in front and "app_file: index.html" in front
    described = re.search(r"short_description: (.*)", front)[1]
    assert len(described) <= 60
    with pytest.raises(FileExistsError):
        build(out)


def test_the_page_gets_the_article_and_a_final_build_needs_the_authors_text(tmp_path, monkeypatch):
    out = tmp_path / "space"
    build(out)
    sections = json.loads((out / "data.json").read_text())["article"]
    assert [section["number"] for section in sections] == [1, 2, 3, 4, 5, 6, 7]
    assert {figure["file"] for section in sections if (figure := section["figure"])} == set(IMAGES)
    empty = tmp_path / "sections"
    empty.mkdir()
    for number in range(1, 8):
        (empty / f"{number}.md").write_text("<!-- nothing written -->\n")
    monkeypatch.setattr(space_article, "SECTIONS", empty)
    with pytest.raises(ValueError, match="hold no text"):
        build(tmp_path / "final", final=True)
    assert not (tmp_path / "final").exists()
