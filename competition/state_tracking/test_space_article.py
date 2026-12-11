"""The article of the Space: the authors' text is escaped and never invented, and every table number is the sheet's."""

import pytest

from . import space_article
from .space_article import ARTICLE, Ref, article, paragraphs, shown
from .writeup_numbers import NUMBERS, SAVINGS

TITLES = [
    "The result",
    "Why it is useful",
    "What the reward changes",
    "Seeds",
    "Limits and transfer",
    "Data, evaluation and how to reproduce",
    "Platforms used",
]


def test_paragraphs_keep_only_code_and_https_links():
    text = (
        "<!-- a note\nover two lines -->\n"
        "First   line\nwraps here, with `a < b` and <b>bold</b> & more.\n\n\n"
        "See [the page](https://example.org/a?b=1) and [not this](http://example.org) and [nor this](javascript:x).\n"
    )
    assert paragraphs(text) == [
        "First line wraps here, with <code>a &lt; b</code> and &lt;b&gt;bold&lt;/b&gt; &amp; more.",
        'See <a href="https://example.org/a?b=1">the page</a> and [not this](http://example.org) and '
        "[nor this](javascript:x).",
    ]
    assert paragraphs("<!-- only a comment -->\n\n  \n") == []


def test_every_table_number_is_the_sheet_s(monkeypatch):
    values = shown()
    assert len(values) == len(NUMBERS) + len(SAVINGS)
    assert values[1, "release, score"] == "0.496" and values[8, "training replies"] == "2,256"
    assert values[1, "fewer generated tokens, adapter against release"] == "41%"
    assert values[9, "the rule fixed before collection is met"] == "yes"
    rows = [row for section in ARTICLE for table in section.tables for row in table.rows]
    assert all(isinstance(row[0], str) and row[0] for row in rows), "the first cell of a row is its label"
    numbers = [cell for row in rows for cell in row[1:] if cell != ""]
    assert numbers and all(isinstance(cell, Ref) and cell in values for cell in numbers), "no number is typed by hand"
    assert all(len(row) == len(table.head) for section in ARTICLE for table in section.tables for row in table.rows)
    monkeypatch.setattr(space_article, "mismatches", lambda: ["claim 1, release, score: shown 0.496, stored 0.5"])
    with pytest.raises(ValueError, match="does not match its files"):
        shown()


def test_a_cell_that_names_no_number_stops_the_build(monkeypatch):
    broken = ARTICLE[0]._replace(tables=(ARTICLE[0].tables[0]._replace(rows=(("Label", Ref(1, "no such number")),)),))
    monkeypatch.setattr(space_article, "ARTICLE", (broken, *ARTICLE[1:]))
    with pytest.raises(ValueError, match="no such number"):
        article(final=False)


def test_the_article_holds_the_authors_text_and_refuses_a_final_build_without_it(tmp_path, monkeypatch):
    assert sorted(p.name for p in space_article.SECTIONS.iterdir()) == [f"{n}.md" for n in range(1, 8)]
    monkeypatch.setattr(space_article, "SECTIONS", tmp_path)
    for number in range(1, 8):
        (tmp_path / f"{number}.md").write_text(f"<!-- Section {number} -->\n")
    draft = article(final=False)
    assert [s["title"] for s in draft] == TITLES and all(s["paragraphs"] == [] for s in draft)
    assert draft[0]["tables"][0]["rows"][0] == ["Mean credit", "0.496", "0.701"]
    assert draft[0]["tables"][0]["rows"][2] == ["Replies cut off at 768 tokens", "3", "0"]
    with pytest.raises(ValueError, match=r"Sections \[1, 2, 3, 4, 5, 6, 7\] hold no text"):
        article(final=True)
    for number in range(1, 7):
        (tmp_path / f"{number}.md").write_text(f"<!-- Section {number} -->\nWritten for {number}.\n\nSecond.\n")
    with pytest.raises(ValueError, match=r"Sections \[7\] hold no text"):
        article(final=True)
    (tmp_path / "7.md").write_text("Team lead: @someone\n")
    final = article(final=True)
    assert final[2]["paragraphs"] == ["Written for 3.", "Second."] and final[6]["paragraphs"] == [
        "Team lead: @someone"
    ]


def test_query_switch_tables_show_the_missed_pair_and_the_two_bin_states():
    section = article(final=False)[4]
    by_header = {table["head"][0]: table["rows"] for table in section["tables"]}
    comparison = by_header["Changing the target"]
    assert comparison[1] == ["Target later, right of 36", "36", "36"]
    assert comparison[2] == ["Pairs solved of 36", "36", "35"]
    assert comparison[-2][-1] == "40.7%" and comparison[-1][-1] == "no"
    assert [r[1:] for r in by_header["History 12"]] == [["25", "8"], ["8", "25"], ["16", "25"], ["16", "20"]]
    assert by_header["Same question, same updates"] == [
        ["Fjord listed first", "16", "20"],
        ["Fjord listed third", "16", "16"],
    ]
