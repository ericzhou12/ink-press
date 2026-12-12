"""The Space's files: what the replay data holds and that the page asks for nothing it does not ship."""

import json
import re

import pytest

from . import space_article
from .paired_replies import ARMS, questions, summary
from .space_demo import PAGE, build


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


def test_the_built_folder_holds_the_page_its_data_and_the_figures_the_article_places(tmp_path, monkeypatch):
    text = tmp_path / "article.md"
    figures = ("03-right-within-tokens.png", "09-reward-assignment.png", "01-headline.png")
    text.write_text("# Title\n\nWords.\n\n" + "".join(f"![A figure](../figures/{name})\n\n" for name in figures))
    monkeypatch.setattr(space_article, "TEXT", text)
    out = tmp_path / "space"
    build(out)
    placed = {"03-right-within-tokens.png", "09-reward-assignment.png"}
    assert {path.name for path in out.iterdir()} == {*PAGE, *placed, "data.json"}
    data = json.loads((out / "data.json").read_text())
    assert data["cap"] == 768 and len(data["questions"]) == 60
    assert data["article"]["title"] == "Title"
    blocks = data["article"]["blocks"]
    assert [block["kind"] for block in blocks] == ["paragraph", "figure", "figure", "figure"]
    assert {block["file"] for block in blocks[1:] if not block["chart"]} == placed, "an image ships only for these"
    assert [panel["label"] for panel in blocks[3]["chart"]][:2] == ["Mean credit", "Tokens a reply"]
    page = (out / "index.html").read_text()
    asked = set(re.findall(r'(?:src|href)="([^"#]+)"', page)) | set(re.findall(r'fetch\("([^"]+)"\)', page))
    assert asked == {"data.json"}, "the page itself names no file but its data"
    addresses = re.findall(r"https?://[^\"'\s]+", page)
    assert addresses == ["http://www.w3.org/2000/svg"], "the only address is the name of SVG, which loads nothing"
    front = (out / "README.md").read_text().split("---")[1]
    assert "sdk: static" in front and "app_file: index.html" in front
    described = re.search(r"short_description: (.*)", front)[1]
    assert len(described) <= 60
    with pytest.raises(FileExistsError):
        build(out)


def test_the_repository_s_article_builds_and_a_final_build_needs_the_authors_text(tmp_path, monkeypatch):
    build(tmp_path / "draft")
    assert (tmp_path / "draft" / "data.json").is_file()
    text = tmp_path / "article.md"
    text.write_text("<!-- nothing written -->\n")
    monkeypatch.setattr(space_article, "TEXT", text)
    with pytest.raises(ValueError, match="lacks any text"):
        build(tmp_path / "final", final=True)
    assert not (tmp_path / "final").exists()
