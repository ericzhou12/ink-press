"""The article part of the Space: the authors' markdown file rendered whole, with the figures and tables they
place in it. A placed table reads every number from the numbers sheet. No sentence comes from here: an empty
file gives an empty article, and a final build refuses one.

List the tables an author can place: python -m competition.state_tracking.space_article
"""

import html
import itertools
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

from .figure_specs import panels_of
from .writeup_numbers import NUMBERS, SAVINGS, mismatches

HERE = Path(__file__).parent
TEXT = HERE / "space" / "article.md"
FIGURES = HERE / "figures"
COMMENT = re.compile(r"<!--.*?-->", flags=re.DOTALL)
TAG = re.compile(r"<[^>]+>")
CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*([^*]+)\*\*")
ITALIC = re.compile(r"\*([^*]+)\*")
LINK = re.compile(r"\[([^\]]+)\]\((https://[^\s)]+)\)")
HEADING = re.compile(r"(#{1,4}) +(.+)")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)\)")
PLACED = re.compile(r"\[table: ([a-z0-9-]+)\]")
ITEM = re.compile(r"([-*]|\d+\.) +(.+)")
CITE = re.compile(r"\[(\d+)\](?!\()")
CITED = re.compile(r"#ref-(\d+)")
HANDLE = re.compile(r"(?<![\w/])@([A-Za-z0-9-]+)")
TEAM_LEAD = re.compile(r"Team lead: @[A-Za-z0-9-]+")
PLATFORMS = "platforms used"  # the heading the rules ask for, compared without case or a closing colon
REFERENCES = "references"  # the heading over the numbered list a citation [n] links into


class Ref(NamedTuple):
    """A cell that shows one number of the sheet: its claim and its label there."""

    claim: int
    label: str


class Table(NamedTuple):
    """A table an author places with a line ``[table: name]``."""

    name: str
    caption: str
    head: tuple[str, ...]
    rows: tuple[tuple, ...]


TABLES = (
    Table(
        "headline",
        "The 60 development questions at three sampling seeds, 180 replies a model, both in one job (results/paired-dev-1)",
        ("", "Release", "Adapter"),
        (
            ("Mean credit", Ref(1, "release, score"), Ref(1, "adapter, score")),
            ("Right answers of 180", Ref(1, "release, right of 180"), Ref(1, "adapter, right of 180")),
            (
                "Replies cut off at 768 tokens",
                Ref(1, "release, replies cut off of 180"),
                Ref(1, "adapter, replies cut off of 180"),
            ),
            (
                "Mean generated tokens",
                Ref(1, "release, mean generated tokens"),
                Ref(1, "adapter, mean generated tokens"),
            ),
            ("Fewer generated tokens than the release", "", Ref(1, "fewer generated tokens, adapter against release")),
        ),
    ),
    Table(
        "held-out",
        "Held-out questions at one sampling seed, the 54 that all three models answered (results/heldout-1)",
        ("", "Release", "Supervised adapter", "Adapter"),
        (
            (
                "Right answers of 54",
                Ref(2, "release, right of 54"),
                Ref(2, "supervised adapter, right of 54"),
                Ref(2, "adapter, right of 54"),
            ),
            (
                "Mean generated tokens",
                Ref(2, "release, mean generated tokens"),
                Ref(2, "supervised adapter, mean generated tokens"),
                Ref(2, "adapter, mean generated tokens"),
            ),
        ),
    ),
    Table(
        "time-and-budget",
        "The same 180 replies a model, one request at a time on one H200 (results/paired-dev-1)",
        ("", "Release", "Adapter"),
        (
            ("Mean seconds a reply", Ref(1, "release, mean seconds a reply"), Ref(1, "adapter, mean seconds a reply")),
            ("Less time a reply than the release", "", Ref(1, "fewer seconds a reply, adapter against release")),
            (
                "Right within 256 generated tokens, of 180",
                Ref(6, "development, right within 256 tokens of 180: release"),
                Ref(6, "development, right within 256 tokens of 180: adapter"),
            ),
        ),
    ),
    Table(
        "reward-assignment",
        "Three runs at training seed 2 that differ only in which correct reply gets which reward, on the 60 development questions (results/rank-direction-1)",
        ("Rewards assigned", "Right answers of 60", "Mean generated tokens"),
        (
            ("Shortest first", Ref(3, "short-first, right"), Ref(3, "short-first, mean generated tokens")),
            ("Permuted", Ref(3, "permuted, right"), Ref(3, "permuted, mean generated tokens")),
            ("Reversed", Ref(3, "reversed, right"), Ref(3, "reversed, mean generated tokens")),
        ),
    ),
    Table(
        "training-seeds",
        "36 new questions at sampling seed 0, three training seeds (results/seed-stability-1)",
        ("", "Right answers of 36", "Mean generated tokens", "Fewer tokens than the release"),
        (
            ("Release", Ref(9, "release, right of 36"), Ref(9, "release, mean generated tokens"), ""),
            (
                "Training seed 0, submitted",
                Ref(9, "seed 0, the submitted adapter, right of 36"),
                Ref(9, "seed 0, mean generated tokens"),
                Ref(9, "seed 0: fewer generated tokens"),
            ),
            (
                "Training seed 2",
                Ref(9, "seed 2, right of 36"),
                Ref(9, "seed 2, mean generated tokens"),
                Ref(9, "seed 2: fewer generated tokens"),
            ),
            (
                "Training seed 3",
                Ref(9, "seed 3, trained for this check, right of 36"),
                Ref(9, "seed 3, mean generated tokens"),
                Ref(9, "seed 3: fewer generated tokens"),
            ),
        ),
    ),
    Table(
        "off-task",
        "Off the trained task, one sampling seed each. The supervised adapter was scored in a separate job with the same settings (results/gym-transfer-1, gym-sft-1, crux-o-2, math-guard-1)",
        ("", "Release", "Adapter", "Supervised adapter"),
        (
            (
                "Reasoning Gym, right answers of 100",
                Ref(4, "Reasoning Gym: release, right of 100"),
                Ref(4, "Reasoning Gym: adapter, right of 100"),
                Ref(6, "Reasoning Gym: supervised adapter, right of 100"),
            ),
            (
                "Reasoning Gym, mean generated tokens",
                Ref(4, "Reasoning Gym: release, mean generated tokens"),
                Ref(4, "Reasoning Gym: adapter, mean generated tokens"),
                Ref(6, "Reasoning Gym: supervised adapter, mean generated tokens"),
            ),
            (
                "CRUXEval-O, right answers of 64",
                Ref(4, "CRUXEval-O: release, right"),
                Ref(4, "CRUXEval-O: adapter, right"),
                "",
            ),
            (
                "CRUXEval-O, mean generated tokens",
                Ref(4, "CRUXEval-O: release, mean generated tokens"),
                Ref(4, "CRUXEval-O: adapter, mean generated tokens"),
                "",
            ),
            (
                "Math, share right of 50 problems",
                Ref(4, "Math: release, share right"),
                Ref(4, "Math: adapter, share right"),
                "",
            ),
            (
                "Math, mean generated tokens",
                Ref(4, "Math: release, mean generated tokens"),
                Ref(4, "Math: adapter, mean generated tokens"),
                "",
            ),
        ),
    ),
    Table(
        "any-bin",
        "In the original task, the question always names the first bin. Each of 18 new histories has two questions with different answers, repeated after swapping the bins’ starting positions. A pair means both questions in one order. One sampling seed (results/query-switch-1).",
        ("Changing the target", "Release", "Adapter"),
        (
            (
                "Target first, right of 36",
                Ref(12, "release, first right of 36"),
                Ref(12, "adapter, first right of 36"),
            ),
            (
                "Target later, right of 36",
                Ref(12, "release, later right of 36"),
                Ref(12, "adapter, later right of 36"),
            ),
            ("Pairs solved of 36", Ref(12, "release, pairs solved of 36"), Ref(12, "adapter, pairs solved of 36")),
            (
                "Histories with all four right, of 18",
                Ref(12, "release, all four right of 18"),
                Ref(12, "adapter, all four right of 18"),
            ),
            ("Total tokens on later targets", Ref(12, "release, later tokens"), Ref(12, "adapter, later tokens")),
            ("Fewer tokens on later targets both solved", "", Ref(12, "fewer tokens on later targets both solved")),
            (
                "Combined rule met: no fewer right on either count, and at least 20% fewer tokens on later targets both solved",
                "",
                Ref(12, "combined rule met"),
            ),
        ),
    ),
    Table(
        "any-bin-history",
        "History 12, the one with the adapter's miss: the counts of two of its bins over its last four steps (results/query-switch-1/example.json).",
        ("History 12", "Fjord", "Krill"),
        (
            ("After step 9", Ref(12, "fjord after step 9"), Ref(12, "krill after step 9")),
            ("10. Swap krill and fjord", Ref(12, "fjord after step 10"), Ref(12, "krill after step 10")),
            ("11. Double fjord", Ref(12, "fjord after step 11"), Ref(12, "krill after step 11")),
            ("12. Remove five from krill", Ref(12, "fjord after step 12"), Ref(12, "krill after step 12")),
        ),
    ),
    Table(
        "any-bin-order",
        "The answers to the question about fjord on history 12, with fjord listed first and listed third in the starting line. Reordering the line also changes the sampling stream.",
        ("Same question, same updates", "Release", "Adapter"),
        (
            ("Fjord listed first", Ref(12, "fjord first, release answer"), Ref(12, "fjord first, adapter answer")),
            ("Fjord listed third", Ref(12, "fjord third, release answer"), Ref(12, "fjord third, adapter answer")),
        ),
    ),
    Table(
        "harder-versions",
        "Harder versions of the task and one outside check, one sampling seed each (results/mit-length-1, two-sources-1, ifeval-1)",
        ("", "Release", "Adapter"),
        (
            (
                "Lists of 24 steps, right answers of 18",
                Ref(7, "24-step lists: release, right of 18"),
                Ref(7, "24-step lists: adapter, right of 18"),
            ),
            (
                "Sum of two bins from one starting count, right of 40",
                Ref(10, "one starting count: release, right of 40"),
                Ref(10, "one starting count: adapter, right of 40"),
            ),
            (
                "Sum of two bins from two starting counts, right of 40",
                Ref(10, "two starting counts: release, right of 40"),
                Ref(10, "two starting counts: adapter, right of 40"),
            ),
            (
                "IFEval at minimal effort, prompts with every instruction met, of 80",
                Ref(11, "release, prompts with every instruction met"),
                Ref(11, "adapter, prompts with every instruction met"),
            ),
        ),
    ),
)


def shown() -> dict[tuple[int, str], str]:
    """Every number of the sheet as the sheet shows it, by claim and label. Raises ValueError when a number of the
    sheet no longer matches its file, or when two entries of one claim share a label."""
    wrong = mismatches()
    if wrong:
        raise ValueError("The numbers sheet does not match its files: " + "; ".join(wrong))
    values = {}
    for number in NUMBERS:
        text = {True: "yes", False: "no"}[number.shown] if isinstance(number.shown, bool) else f"{number.shown:,}"
        values.setdefault((number.claim, number.label), []).append(text)
    for saving in SAVINGS:
        values.setdefault((saving.claim, saving.label), []).append(f"{saving.percent}%")
    twice = sorted(key for key, found in values.items() if len(found) > 1)
    if twice:
        raise ValueError(f"The numbers sheet holds these labels twice: {twice}")
    return {key: found[0] for key, found in values.items()}


def inline(text: str) -> str:
    """One run of the authors' text as HTML: escaped, with `code`, **bold**, *italic* and [text](https://...)
    links kept, and a citation [n] linked to item n of the references. Nothing inside a code span is read as
    markup."""
    parts = CODE.split(html.escape(" ".join(text.split()), quote=False))
    for index in range(0, len(parts), 2):
        marked = ITALIC.sub(r"<em>\1</em>", BOLD.sub(r"<strong>\1</strong>", parts[index]))
        linked = LINK.sub(r'<a href="\2">\1</a>', marked)
        parts[index] = CITE.sub(r'<a class="cite" href="#ref-\1">[\1]</a>', linked)
    return "".join(f"<code>{part}</code>" if index % 2 else part for index, part in enumerate(parts))


def figure_file(target: str) -> str:
    """The gallery file an image line names: the last part of its path, which from the article's folder is
    ``../figures/NAME.png``. Raises ValueError when the gallery holds no figure of that name."""
    name = target.rsplit("/", 1)[-1]
    if not name.endswith(".png") or not (FIGURES / name).is_file():
        raise ValueError(f"The figure gallery holds no figure for {target!r}")
    return name


def typed_table(lines: list[str]) -> dict:
    """A table the authors typed with pipes, shown as typed: the first line is its head and the second the rule
    under it, each cell as ``inline`` gives it. Raises ValueError when the rule is missing or a row has another
    number of cells."""
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    if len(rows) < 2 or any(set(cell) - set("-: ") or not cell for cell in rows[1]):
        raise ValueError(f"A typed table needs a line of dashes under its head: {lines[0]!r}")
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"A typed table has rows of different lengths: {lines[0]!r}")
    head, *body = [[inline(cell) for cell in row] for row in (rows[0], *rows[2:])]
    return {"kind": "table", "caption": "", "head": head, "rows": body}


def classify(line: str) -> tuple[str, object]:
    """What one line of the authors' file is, with what it holds: a blank, a heading (level, title), a figure
    (caption, target), a placed table (name), a row of a typed table, a list item (its number, or None for a
    bullet, and its text) or text."""
    stripped = line.strip()
    if not stripped:
        return "blank", ""
    if match := HEADING.fullmatch(stripped):
        return "heading", (len(match[1]), match[2])
    if match := IMAGE.fullmatch(stripped):
        return "figure", (match[1], match[2])
    if match := PLACED.fullmatch(stripped):
        return "placed", match[1]
    if stripped.startswith("|"):
        return "row", stripped
    if match := ITEM.fullmatch(stripped):
        return "item", (match[1].removesuffix(".") if match[1][0].isdigit() else None, match[2])
    return "text", stripped


def blocks(text: str) -> list[dict]:
    """The authors' markdown as the page's blocks in order: headings, paragraphs, lists, figures and tables, with
    comments dropped. A line of text right under a list item continues that item. Every cell of a table is HTML.
    The numbered list under a heading "References" gives each item the anchor ``ref-<its number>``. Raises
    ValueError as ``shown``, ``figure_file`` and ``typed_table`` do, on a placed table TABLES does not hold, and
    on a citation [n] that no reference carries."""
    values = shown()
    named = {table.name: table for table in TABLES}
    lines: list[tuple[str, object]] = []
    for raw in COMMENT.sub("", text).splitlines():
        kind, held = classify(raw)
        if kind == "text" and lines and lines[-1][0] == "item":
            numbered, item = lines[-1][1]
            lines[-1] = ("item", (numbered, f"{item} {held}"))
        else:
            lines.append((kind, held))
    found: list[dict] = []
    heading = ""
    for kind, group in itertools.groupby(lines, key=lambda line: line[0]):
        held = [line[1] for line in group]
        if kind == "text":
            found.append({"kind": "paragraph", "html": inline(" ".join(held))})
        elif kind == "row":
            found.append(typed_table(held))
        elif kind == "item":
            numbered = held[0][0] is not None
            anchors = [f"ref-{number}" for number, _ in held] if numbered and heading == REFERENCES else None
            found.append(
                {"kind": "list", "numbered": numbered, "items": [inline(item) for _, item in held], "ids": anchors}
            )
        elif kind == "heading":
            found.extend({"kind": "heading", "level": level, "html": inline(title)} for level, title in held)
            heading = held[-1][1].strip(" :").lower()
        elif kind == "figure":
            found.extend(
                {
                    "kind": "figure",
                    "file": file,
                    "alt": caption,
                    "caption": inline(caption),
                    "chart": panels_of(file),
                }
                for caption, file in ((caption, figure_file(target)) for caption, target in held)
            )
        elif kind == "placed":
            unknown = sorted(set(held) - set(named))
            if unknown:
                raise ValueError(f"The article places tables that do not exist: {unknown}")
            found.extend(
                {
                    "kind": "table",
                    "caption": html.escape(named[name].caption, quote=False),
                    "head": [html.escape(cell, quote=False) for cell in named[name].head],
                    "rows": [
                        [html.escape(values[c] if isinstance(c, Ref) else c, quote=False) for c in row]
                        for row in named[name].rows
                    ],
                }
                for name in held
            )
    anchors = {anchor for block in found if block["kind"] == "list" for anchor in block["ids"] or ()}
    cited = {f"ref-{number}" for number in CITED.findall(json.dumps(found))}
    if cited - anchors:
        raise ValueError(
            f"These citations have no numbered item under a heading 'References': {sorted(cited - anchors)}"
        )
    return found


def article(*, final: bool) -> dict:
    """The authors' article for the page: its title, which is a first-level heading that opens the file, and its
    blocks, with the other headings shifted so that the highest of them is the page's second level. Each @handle
    of the paragraph under the title links to that GitHub account. Raises
    ValueError as ``blocks`` does, on a table cell that names no number of the sheet and, when ``final``, on a
    file with no text, with no line ``Team lead: @handle`` or with no heading "Platforms used"."""
    values = shown()
    missing = sorted(
        c for table in TABLES for row in table.rows for c in row if isinstance(c, Ref) and c not in values
    )
    if missing:
        raise ValueError(f"These table cells name no number of the sheet: {missing}")
    text = TEXT.read_text(encoding="utf-8")
    found = blocks(text)
    opens_on_title = bool(found) and found[0]["kind"] == "heading" and found[0]["level"] == 1
    title = found.pop(0)["html"] if opens_on_title else None
    if title and found and found[0]["kind"] == "paragraph":
        parts = re.split(r"(<code>.*?</code>)", found[0]["html"])
        found[0]["html"] = "".join(
            part if index % 2 else HANDLE.sub(r'<a href="https://github.com/\1">@\1</a>', part)
            for index, part in enumerate(parts)
        )
    headings = [block for block in found if block["kind"] == "heading"]
    top = min((block["level"] for block in headings), default=2)
    for block in headings:
        block["level"] = min(4, block["level"] - top + 2)
    if final:
        lacks = []
        if not found:
            lacks.append("any text")
        if not TEAM_LEAD.search(COMMENT.sub("", text)):
            lacks.append("the line 'Team lead: @handle'")
        if PLATFORMS not in {TAG.sub("", block["html"]).strip(" :").lower() for block in headings}:
            lacks.append("a heading 'Platforms used'")
        if lacks:
            raise ValueError(f"A final build needs an article of the authors, and this one lacks {', '.join(lacks)}")
    return {"title": title, "blocks": found}


def main() -> None:
    sys.stdout.write("".join(f"[table: {table.name}]  {table.caption}\n" for table in TABLES))


if __name__ == "__main__":
    main()
