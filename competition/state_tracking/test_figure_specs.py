"""The figures the page draws: each is a figure of the gallery, holds the numbers of the records, and uses only
marks and colours the page knows how to draw."""

import math
import re

import pytest

from .figure_gallery import FAMILY, FIGURES, benchmarks, read
from .figure_specs import SPECS, panels_of
from .space_article import HERE


def numbers(panel: dict) -> list[float]:
    if panel["type"] == "bars":
        return [bar["value"] for group in panel["groups"] for bar in group["bars"]]
    if panel["type"] == "lines":
        return [value for line in panel["series"] for value in line["values"]]
    if panel["type"] == "rows":
        return [point["value"] for row in panel["rows"] for point in row["points"]]
    return [part["value"] for row in panel["rows"] for part in row["parts"]]


def colours(panel: dict) -> set[str]:
    if panel["type"] == "bars":
        return {bar["color"] for group in panel["groups"] for bar in group["bars"]}
    if panel["type"] == "lines":
        return {line["color"] for line in panel["series"]}
    if panel["type"] == "rows":
        return {point["color"] for row in panel["rows"] for point in row["points"]}
    return {part["color"] for row in panel["rows"] for part in row["parts"]}


def test_every_drawn_figure_is_a_gallery_figure_with_marks_the_page_can_draw():
    page = (HERE / "space" / "index.html").read_text()
    drawn = set(re.findall(r"(\w+): draw\w+", re.search(r"const DRAW = \{(.*?)\};", page)[1]))
    paints = set(re.findall(r"(\w+): \"var\(", re.search(r"const PAINT = \{(.*?)\};", page, flags=re.S)[1]))
    assert set(SPECS) <= {name for name, *_ in FIGURES}
    for name in SPECS:
        panels = panels_of(f"{name}.png")
        assert panels, name
        for panel in panels:
            assert panel["type"] in drawn and panel["label"], (name, panel["type"])
            assert colours(panel) <= paints, (name, colours(panel) - paints)
            assert numbers(panel) and all(math.isfinite(value) for value in numbers(panel)), name
            if panel["type"] == "lines":
                assert all(len(line["values"]) == len(line["texts"]) == len(panel["x"]) for line in panel["series"])
            if panel.get("top") is not None:
                assert max(numbers(panel)) <= panel["top"], (name, "a mark would pass the top of its panel")
            if panel["type"] == "rows":
                assert all(panel["low"] <= value <= panel["high"] for value in numbers(panel)), name
            assert {color for _, color in panel.get("legend", [])} <= colours(panel), name
    assert panels_of("03-right-within-tokens.png") is None, "a figure with no panels is shown as its image"


def test_the_headline_and_the_overview_hold_the_records_numbers():
    pooled = read("paired-dev-1/audit.json")["pooled"]
    credit, tokens, right, seconds = panels_of("01-headline.png")
    assert [bar["value"] for bar in tokens["groups"][0]["bars"]] == [
        pooled["release"]["mean_generated_tokens"],
        pooled["adapter"]["mean_generated_tokens"],
    ]
    assert [bar["text"] for bar in right["groups"][0]["bars"]] == ["177", "179"]
    assert [bar["text"] for bar in credit["groups"][0]["bars"]] == ["0.496", "0.701"]
    assert [bar["name"] for bar in seconds["groups"][0]["bars"]] == ["Base", "RL"]
    (saved,) = panels_of("13-tokens-saved-every-test.png")
    tests = [row for row in benchmarks() if row[2]["release"][1] is not None]
    assert [row["name"] for row in saved["rows"]] == [name for name, *_ in tests]
    for row, (_, _, arms) in zip(saved["rows"], tests, strict=True):
        assert row["points"][0]["value"] == pytest.approx(100 * (1 - arms["adapter"][1] / arms["release"][1]))
    assert [row["points"][0]["color"] for row in saved["rows"]] == ["rl"] * FAMILY + ["soft"] * (len(tests) - FAMILY)
    assert (
        saved["rows"][0]["points"][0]["text"] == "41%"
        and saved["rows"][0]["detail"] == "387 to 227 tokens, 180 replies"
    )


def test_three_models_stand_in_one_order_and_the_accuracy_rows_carry_their_counts():
    held = panels_of("07-held-out.png")[0]["groups"][0]["bars"]
    assert [bar["full"] for bar in held] == ["Base model", "SFT adapter", "RL adapter"] and [
        bar["value"] for bar in held
    ] == [49, 51, 54]
    gym = panels_of("15-off-task-tokens.png")[0]
    assert gym["label"] == "Reasoning Gym (100)" and [bar["name"] for bar in gym["groups"][0]["bars"]] == [
        "Base",
        "SFT",
        "RL",
    ]
    (right,) = panels_of("14-right-answers-every-test.png")
    sides = {row["name"]: row["side"] for row in right["rows"]}
    assert sides["Development questions"] == "177 and 179 of 180" and sides["Lists of 24 steps"] == "18 and 17 of 18"
    assert sides["Reasoning Gym"] == "95 and 95 of 100" and len(sides) == 11


def test_the_other_figures_hold_the_counts_the_article_quotes():
    (ifeval,) = panels_of("20-ifeval-outcomes.png")
    assert [[part["value"] for part in row["parts"]] for row in ifeval["rows"]] == [[68, 5, 7], [69, 9, 2]]
    right, tokens = panels_of("18-lists-of-24-steps.png")
    assert [bar["value"] for bar in right["groups"][0]["bars"]] == [18, 17] and tokens["x"] == [
        "2",
        "4",
        "8",
        "12",
        "16",
        "20",
    ]
    right, _ = panels_of("31-asking-about-any-bin.png")
    assert [[bar["value"] for bar in group["bars"]] for group in right["groups"]] == [[36, 35], [36, 36]]
    (direct,) = panels_of("32-direct-answers.png")
    assert direct["series"][0]["texts"][:4] == ["99%", "62%", "12%", "5%"]
    (gym,) = panels_of("16-reasoning-gym-by-task.png")
    assert len(gym["rows"]) == 10 and gym["rows"][0]["name"] == "String splitting"
    tokens, right = panels_of("10-reward-assignment-off-task.png")
    assert [bar["text"] for bar in tokens["groups"][0]["bars"]] == ["323", "470"]
    assert [bar["value"] for bar in right["groups"][0]["bars"]] == [99, 97]
