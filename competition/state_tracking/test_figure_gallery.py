"""The figure gallery: its index matches the files, and the values it draws are the readouts'."""

import re
from pathlib import Path

import pytest

from . import figure_gallery
from .figure_gallery import FIGURES, benchmarks

FOLDER = Path(__file__).parent / "figures"


def test_the_index_lists_exactly_the_figures_in_the_folder():
    names = [name for name, *_ in FIGURES]
    assert len(names) == len(set(names)) and all(re.fullmatch(r"\d\d-[a-z0-9-]+", name) for name in names)
    assert sorted(path.stem for path in FOLDER.glob("*.png")) == sorted(names)
    index = (FOLDER / "README.md").read_text()
    assert re.findall(r"^\| `([^`]+)\.png` \|", index, flags=re.MULTILINE) == names
    assert all(title in index for _, title, *_ in FIGURES)


def test_the_overview_rows_are_the_readouts_values():
    rows = {name: (questions, arms) for name, questions, arms in benchmarks()}
    assert list(rows)[: figure_gallery.FAMILY] == [
        "Development questions",
        "Held-out questions",
        "New questions",
        "Lists of 24 steps",
        "Sum of two bins",
        "Asking about any bin",
    ]
    assert rows["Asking about any bin"][0] == 72
    assert [rows["Asking about any bin"][1][arm][0] for arm in ("release", "adapter")] == [72, 71]
    questions, arms = rows["Development questions"]
    assert questions == 180 and (arms["release"][0], arms["adapter"][0]) == (177, 179)
    assert round(100 * (1 - arms["adapter"][1] / arms["release"][1])) == 41
    assert rows["Sum of two bins"][1]["adapter"][0] == 80 and rows["Sum of two bins"][1]["release"][0] == 77
    assert rows["Reasoning Gym"][1]["supervised"] == (98, pytest.approx(419.22))
    assert all(arms[arm][0] <= questions for questions, arms in rows.values() for arm in arms)


def test_the_colours_are_one_per_model():
    colours = figure_gallery.COLORS
    assert set(colours) == set(figure_gallery.NAMES) and len(set(colours.values())) == len(colours)
