"""The article part of the Space: seven sections, each with the authors' text from its file under
space/sections/ and with tables whose every number is read from the numbers sheet. No sentence comes from
here: an empty section file gives an empty section, and a final build refuses one.
"""

import html
import re
from pathlib import Path
from typing import NamedTuple

from .writeup_numbers import NUMBERS, SAVINGS, mismatches

SECTIONS = Path(__file__).parent / "space" / "sections"
COMMENT = re.compile(r"<!--.*?-->", flags=re.DOTALL)
CODE = re.compile(r"`([^`]+)`")
LINK = re.compile(r"\[([^\]]+)\]\((https://[^\s)]+)\)")


class Ref(NamedTuple):
    """A cell that shows one number of the sheet: its claim and its label there."""

    claim: int
    label: str


class Table(NamedTuple):
    caption: str
    head: tuple[str, ...]
    rows: tuple[tuple, ...]


class Section(NamedTuple):
    number: int
    title: str
    tables: tuple[Table, ...] = ()
    figure: tuple[str, str] | None = None


ARTICLE = (
    Section(
        1,
        "The result",
        (
            Table(
                "The 60 development questions at three sampling seeds, 180 replies a model, both in one job "
                "(results/paired-dev-1)",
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
                    (
                        "Fewer generated tokens than the release",
                        "",
                        Ref(1, "fewer generated tokens, adapter against release"),
                    ),
                ),
            ),
            Table(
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
        ),
        ("budget.png", "Correct answers by generated-token threshold for the release and the adapter."),
    ),
    Section(
        2,
        "Why it is useful",
        (
            Table(
                "The same 180 replies a model, one request at a time on one H200 (results/paired-dev-1)",
                ("", "Release", "Adapter"),
                (
                    (
                        "Mean seconds a reply",
                        Ref(1, "release, mean seconds a reply"),
                        Ref(1, "adapter, mean seconds a reply"),
                    ),
                    (
                        "Less time a reply than the release",
                        "",
                        Ref(1, "fewer seconds a reply, adapter against release"),
                    ),
                    (
                        "Right within 256 generated tokens, of 180",
                        Ref(6, "development, right within 256 tokens of 180: release"),
                        Ref(6, "development, right within 256 tokens of 180: adapter"),
                    ),
                ),
            ),
        ),
    ),
    Section(
        3,
        "What the reward changes",
        (
            Table(
                "Three runs at training seed 2 that differ only in which correct reply gets which reward, on the "
                "60 development questions (results/rank-direction-1)",
                ("Rewards assigned", "Right answers of 60", "Mean generated tokens"),
                (
                    ("Shortest first", Ref(3, "short-first, right"), Ref(3, "short-first, mean generated tokens")),
                    ("Permuted", Ref(3, "permuted, right"), Ref(3, "permuted, mean generated tokens")),
                    ("Reversed", Ref(3, "reversed, right"), Ref(3, "reversed, mean generated tokens")),
                ),
            ),
        ),
        ("rewards.png", "Mean reply length under three assignments of the same rewards."),
    ),
    Section(
        4,
        "Seeds",
        (
            Table(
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
        ),
    ),
    Section(
        5,
        "Limits and transfer",
        (
            Table(
                "Off the trained task, one sampling seed each (results/gym-transfer-1, gym-sft-1, crux-o-2, "
                "math-guard-1)",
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
                "In the original task, the question always names the first bin. Each of 18 new histories has "
                "two questions with different answers, repeated after swapping the bins’ starting positions. "
                "A pair means both questions in one order. One sampling seed (results/query-switch-1).",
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
                    (
                        "Pairs solved of 36",
                        Ref(12, "release, pairs solved of 36"),
                        Ref(12, "adapter, pairs solved of 36"),
                    ),
                    (
                        "Histories with all four right, of 18",
                        Ref(12, "release, all four right of 18"),
                        Ref(12, "adapter, all four right of 18"),
                    ),
                    (
                        "Total tokens on later targets",
                        Ref(12, "release, later tokens"),
                        Ref(12, "adapter, later tokens"),
                    ),
                    (
                        "Fewer tokens on later targets both solved",
                        "",
                        Ref(12, "fewer tokens on later targets both solved"),
                    ),
                    (
                        "Matched or beat both accuracy counts and saved ≥20% on later targets both solved?",
                        "",
                        Ref(12, "combined rule met"),
                    ),
                ),
            ),
            Table(
                "An always-first rule would miss every later target. The release already solved them all. "
                "GRPO used fewer tokens to answer them. The answers alone cannot tell us whether the "
                "model tracked all four bins or reconstructed one count. The one miss came with fjord listed first.",
                ("History 12", "Fjord", "Krill"),
                (
                    ("After step 9", Ref(12, "fjord after step 9"), Ref(12, "krill after step 9")),
                    ("10. Swap krill and fjord", Ref(12, "fjord after step 10"), Ref(12, "krill after step 10")),
                    ("11. Double fjord", Ref(12, "fjord after step 11"), Ref(12, "krill after step 11")),
                    ("12. Remove five from krill", Ref(12, "fjord after step 12"), Ref(12, "krill after step 12")),
                ),
            ),
            Table(
                "Fjord stays at 16. The wrong answer, 20, matches krill’s final count. This is consistent with "
                "returning the wrong bin, but the cause is unknown. Reordering also changes the sampling stream.",
                ("Same question, same updates", "Release", "Adapter"),
                (
                    (
                        "Fjord listed first",
                        Ref(12, "fjord first, release answer"),
                        Ref(12, "fjord first, adapter answer"),
                    ),
                    (
                        "Fjord listed third",
                        Ref(12, "fjord third, release answer"),
                        Ref(12, "fjord third, adapter answer"),
                    ),
                ),
            ),
            Table(
                "Harder versions of the task and one outside check, one sampling seed each (results/mit-length-1, "
                "two-sources-1, ifeval-1)",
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
        ),
        (
            "transfer.png",
            "Generated tokens and correct answers by task for the release, the adapter and a supervised adapter.",
        ),
    ),
    Section(6, "Data, evaluation and how to reproduce"),
    Section(7, "Platforms used"),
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


def paragraphs(text: str) -> list[str]:
    """The authors' paragraphs of one section file as HTML: text escaped, `code` and [text](https://...) links
    kept, comments dropped. Paragraphs are separated by blank lines."""
    blocks = [" ".join(block.split()) for block in COMMENT.sub("", text).split("\n\n")]
    rendered = []
    for block in filter(None, blocks):
        safe = html.escape(block, quote=False)
        safe = CODE.sub(r"<code>\1</code>", safe)
        rendered.append(LINK.sub(r'<a href="\2">\1</a>', safe))
    return rendered


def article(*, final: bool) -> list[dict]:
    """The seven sections for the page. Raises ValueError as ``shown`` does, on a table cell that names no number
    of the sheet, and, when ``final``, on a section whose file holds no text."""
    values = shown()
    missing = sorted(
        cell
        for section in ARTICLE
        for table in section.tables
        for row in table.rows
        for cell in row
        if isinstance(cell, Ref) and cell not in values
    )
    if missing:
        raise ValueError(f"These table cells name no number of the sheet: {missing}")
    sections = []
    for section in ARTICLE:
        prose = paragraphs((SECTIONS / f"{section.number}.md").read_text(encoding="utf-8"))
        sections.append(
            {
                "number": section.number,
                "title": section.title,
                "paragraphs": prose,
                "tables": [
                    {
                        "caption": table.caption,
                        "head": list(table.head),
                        "rows": [[values[c] if isinstance(c, Ref) else c for c in row] for row in table.rows],
                    }
                    for table in section.tables
                ],
                "figure": dict(zip(("file", "alt"), section.figure, strict=True)) if section.figure else None,
            }
        )
    empty = [s["number"] for s in sections if not s["paragraphs"]]
    if final and empty:
        raise ValueError(f"Sections {empty} hold no text of the authors yet: a final build needs all seven")
    return sections
