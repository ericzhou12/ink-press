"""The article of the Space: the authors' markdown is shown as written and escaped, a placed table shows only the
sheet's numbers, and a final build refuses an article that lacks what the rules ask for."""

import re

import pytest

from . import space_article
from .space_article import TABLES, Ref, article, blocks, inline, shown
from .writeup_numbers import NUMBERS, SAVINGS


def test_inline_text_is_escaped_and_keeps_code_emphasis_and_https_links():
    assert inline("First   line\nwraps, with `a < b` and <b>bold</b> & more.") == (
        "First line wraps, with <code>a &lt; b</code> and &lt;b&gt;bold&lt;/b&gt; &amp; more."
    )
    assert inline(
        "See [the page](https://example.org/a?b=1), [not this](http://example.org), [nor this](javascript:x)."
    ) == (
        'See <a href="https://example.org/a?b=1">the page</a>, [not this](http://example.org), [nor this](javascript:x).'
    )
    assert inline("As shown [3][14], not `[2]` nor [x].") == (
        'As shown <a class="cite" href="#ref-3">[3]</a><a class="cite" href="#ref-14">[14]</a>, not <code>[2]</code> nor [x].'
    )
    assert inline("**Strong** and *leaning*, but `2*3*4` stays.") == (
        "<strong>Strong</strong> and <em>leaning</em>, but <code>2*3*4</code> stays."
    )


def test_the_authors_markdown_becomes_the_page_s_blocks_in_order():
    text = (
        "<!-- a note\nover two lines -->\n"
        "# The title\n"
        "### Introduction:\n"
        "One line\nand its second line.\n"
        "### Method\n\n"
        "- first item\n  goes on\n- second\n\n"
        "1. step\n\n"
        "![Right answers within a budget](../figures/03-right-within-tokens.png)\n"
        "[table: headline]\n\n"
        "| Model | Tokens |\n|---|---|\n| Release | 387 |\n"
    )
    found = blocks(text)
    kinds = ["heading", "heading", "paragraph", "heading", "list", "list", "figure", "table", "table"]
    assert [block["kind"] for block in found] == kinds
    assert found[0] == {"kind": "heading", "level": 1, "html": "The title"}
    assert found[1] == {"kind": "heading", "level": 3, "html": "Introduction:"}
    assert found[2] == {"kind": "paragraph", "html": "One line and its second line."}
    assert found[4] == {"kind": "list", "numbered": False, "items": ["first item goes on", "second"], "ids": None}
    assert found[5] == {"kind": "list", "numbered": True, "items": ["step"], "ids": None}
    assert found[6] == {
        "kind": "figure",
        "file": "03-right-within-tokens.png",
        "alt": "Right answers within a budget",
        "caption": "Right answers within a budget",
        "chart": None,
    }
    assert found[7]["caption"].startswith("The 60 development questions")
    assert found[7]["rows"][0] == ["Mean credit", "0.496", "0.701"]
    assert found[7]["rows"][2] == ["Replies cut off at 768 tokens", "3", "0"]
    assert found[8] == {"kind": "table", "caption": "", "head": ["Model", "Tokens"], "rows": [["Release", "387"]]}


def test_a_citation_links_to_the_numbered_reference_of_its_number():
    text = "Shown before [2].\n\n### References:\n\n1. One.\n2. Two, at [a page](https://example.org).\n"
    found = blocks(text)
    assert found[0]["html"] == 'Shown before <a class="cite" href="#ref-2">[2]</a>.'
    assert found[2]["ids"] == ["ref-1", "ref-2"]
    assert blocks("| Benchmark | Saved |\n|---|---|\n| Gym [2] | `~25%` |\n\n### References\n\n2. Two.\n")[0][
        "rows"
    ] == [['Gym <a class="cite" href="#ref-2">[2]</a>', "<code>~25%</code>"]]
    with pytest.raises(ValueError, match=r"no numbered item under a heading 'References': \['ref-3'\]"):
        blocks(text.replace("[2]", "[3]"))
    with pytest.raises(ValueError, match="ref-1"):
        blocks("Cited [1] with no list.\n\n1. A numbered list under no heading.\n")


def test_a_figure_or_a_table_the_repository_lacks_stops_the_build():
    with pytest.raises(ValueError, match="holds no figure for '../figures/99-missing.png'"):
        blocks("![a figure](../figures/99-missing.png)\n")
    with pytest.raises(ValueError, match="holds no figure for '../figures/README.md'"):
        blocks("![a figure](../figures/README.md)\n")
    with pytest.raises(ValueError, match=r"do not exist: \['no-such'\]"):
        blocks("[table: no-such]\n")
    with pytest.raises(ValueError, match="line of dashes"):
        blocks("| a | b |\n| 1 | 2 |\n")
    with pytest.raises(ValueError, match="different lengths"):
        blocks("| a | b |\n|---|---|\n| 1 |\n")


def test_every_table_number_is_the_sheet_s(monkeypatch):
    values = shown()
    assert len(values) == len(NUMBERS) + len(SAVINGS)
    assert values[1, "release, score"] == "0.496" and values[8, "training replies"] == "2,256"
    assert values[1, "fewer generated tokens, adapter against release"] == "41%"
    assert values[9, "the rule fixed before collection is met"] == "yes"
    names = [table.name for table in TABLES]
    assert len(set(names)) == len(names) and all(re.fullmatch(r"[a-z0-9-]+", name) for name in names)
    rows = [row for table in TABLES for row in table.rows]
    assert all(isinstance(row[0], str) and row[0] for row in rows), "the first cell of a row is its label"
    numbers = [cell for row in rows for cell in row[1:] if cell != ""]
    assert numbers and all(isinstance(cell, Ref) and cell in values for cell in numbers), "no number is typed by hand"
    assert all(len(row) == len(table.head) for table in TABLES for row in table.rows)
    monkeypatch.setattr(space_article, "mismatches", lambda: ["claim 1, release, score: shown 0.496, stored 0.5"])
    with pytest.raises(ValueError, match="does not match its files"):
        shown()


def test_a_cell_that_names_no_number_stops_the_build(monkeypatch):
    broken = TABLES[0]._replace(rows=(("Label", Ref(1, "no such number")),))
    monkeypatch.setattr(space_article, "TABLES", (broken, *TABLES[1:]))
    with pytest.raises(ValueError, match="no such number"):
        article(final=False)


def test_the_article_is_the_authors_file_and_a_final_build_needs_what_the_rules_ask_for(tmp_path, monkeypatch):
    text = tmp_path / "article.md"
    monkeypatch.setattr(space_article, "TEXT", text)
    text.write_text("<!-- nothing yet -->\n")
    assert article(final=False) == {"title": None, "blocks": []}
    with pytest.raises(ValueError, match="lacks any text, the line 'Team lead: @handle', a heading 'Platforms used'"):
        article(final=True)
    text.write_text("# A *title*\n### Introduction:\nText.\n#### Detail\nMore.\n### Platforms used:\nModal.\n")
    draft = article(final=False)
    assert draft["title"] == "A <em>title</em>"
    text.write_text("# Title\nTeam lead: @ab-1, with @cd and `@ef`.\n")
    assert article(final=False)["blocks"][0]["html"] == (
        'Team lead: <a href="https://github.com/ab-1">@ab-1</a>, with <a href="https://github.com/cd">@cd</a> and '
        "<code>@ef</code>."
    )
    text.write_text("# A *title*\n### Introduction:\nText.\n#### Detail\nMore.\n### Platforms used:\nModal.\n")
    headings = [(block["level"], block["html"]) for block in draft["blocks"] if block["kind"] == "heading"]
    assert headings == [(2, "Introduction:"), (3, "Detail"), (2, "Platforms used:")]
    with pytest.raises(ValueError, match="lacks the line 'Team lead: @handle'$"):
        article(final=True)
    text.write_text(text.read_text() + "\nTeam lead: @someone\n")
    assert article(final=True)["blocks"][-1] == {"kind": "paragraph", "html": "Team lead: @someone"}


def test_query_switch_tables_show_the_missed_pair_and_the_two_bin_states():
    placed = blocks("[table: any-bin]\n[table: any-bin-history]\n[table: any-bin-order]\n")
    by_header = {table["head"][0]: table["rows"] for table in placed}
    comparison = by_header["Changing the target"]
    assert comparison[1] == ["Target later, right of 36", "36", "36"]
    assert comparison[2] == ["Pairs solved of 36", "36", "35"]
    assert comparison[-2][-1] == "40.7%" and comparison[-1][-1] == "no"
    assert [r[1:] for r in by_header["History 12"]] == [["25", "8"], ["8", "25"], ["16", "25"], ["16", "20"]]
    assert by_header["Same question, same updates"] == [
        ["Fjord listed first", "16", "20"],
        ["Fjord listed third", "16", "16"],
    ]
