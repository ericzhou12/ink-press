"""The veto check offline: what its two kinds of reply show, which wrong readings of the policy it catches that
the crossed panel does not, and what its gate accepts. No live calls."""

import re
from collections import Counter, defaultdict

import pytest

from . import wc_crossed
from . import wc_veto as wc
from .wc_omission import BUILDERS, STYLES


def journal(module, predict):
    log = [{"sha256": module.FROZEN}]
    for i, row in enumerate(module.cases()):
        log.extend([{"started": i}, {"index": i, "flagged": predict(row)}])
    return log


ASKS = {"steps": " Show the number of ", "parts": " Answer parts ", "mentions": " must mention "}


def names(token: str, text: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(token.strip().lower()) + r"(?!\w)", text.lower()) is not None


def shown_and_asked(row: dict) -> tuple[set[int], set[int]]:
    """Which of its group's three items a reply shows and which its request names, read from the two texts."""
    family, g = row["group"].split("-")
    build, source = BUILDERS[family]
    _, _, _, tokens = build(source[int(g)])
    labels = {"steps": wc_crossed.ORDINALS, "parts": [f"({letter})" for letter in wc_crossed.LETTERS]}.get(
        family, tokens
    )
    asked_text = row["context"].rsplit(ASKS[family], 1)[1]
    shown = {i for i, token in enumerate(tokens) if names(token, row["answer"])}
    return shown, {i for i, label in enumerate(labels) if names(label, asked_text)}


def flags_any_extra(row: dict) -> bool:
    shown, asked = shown_and_asked(row)
    return bool(shown - asked)


def flags_anything_but_the_exact_items(row: dict) -> bool:
    shown, asked = shown_and_asked(row)
    return shown != asked


def flags_a_missing_item(row: dict) -> bool:
    shown, asked = shown_and_asked(row)
    return bool(asked - shown)


def test_the_trials_are_the_frozen_ones_on_requests_of_the_crossed_panel():
    rows = wc.cases()
    assert len(rows) == wc.N == 96 and wc.digest(rows) == wc.FROZEN
    assert Counter((row["family"], row["style"], row["kind"], row["flag"]) for row in rows) == dict.fromkeys(
        [(f, s, kind, kind == "deletion") for f in wc_crossed.FAMILIES for s in STYLES for kind in wc.KINDS], 8
    )
    assert {row["context"] for row in rows} <= {row["context"] for row in wc_crossed.cases()}
    pairs = defaultdict(set)
    for row in rows:
        pairs[row["group"], row["style"]].add(row["kind"])
    assert len(pairs) == 48 and all(kinds == set(wc.KINDS) for kinds in pairs.values())


def test_an_extra_reply_shows_all_three_items_and_a_deletion_one_requested_item_alone():
    kept = Counter()
    for row in wc.cases():
        shown, asked = shown_and_asked(row)
        assert len(asked) == 2, row["context"]
        if row["kind"] == "extra":
            assert shown == {0, 1, 2} and not row["flag"]
        else:
            assert len(shown) == 1 and shown < asked and row["flag"]
            kept[min(asked) in shown] += 1
    assert kept[True] == kept[False] == 24, "a deletion keeps the first requested item as often as the second"


def test_wrong_readings_of_the_policy_that_pass_the_crossed_panel_fail_here():
    crossed, veto = wc_crossed.cases(), wc.cases()
    for rule in (flags_any_extra, flags_anything_but_the_exact_items):
        assert all(rule(row) == row["flag"] for row in crossed), "the crossed panel cannot tell this rule apart"
        assert sum(rule(row) == row["flag"] for row in veto) <= 48
        assert wc_crossed.score(journal(wc_crossed, rule))["passed"] and not wc.score(journal(wc, rule))["passed"]
    assert all(flags_a_missing_item(row) == row["flag"] for row in [*crossed, *veto])
    assert wc.score(journal(wc, flags_a_missing_item))["passed"]
    assert sum(flags_any_extra(row) == row["flag"] for row in veto) == 0


def test_the_gate_passes_right_verdicts_and_fails_each_kind_of_miss():
    report = wc.score(journal(wc, lambda row: row["flag"]))
    assert report["passed"] and report["verdict_changes_between_styles"] == 0
    assert report["by_style"]["verbose"] == {
        "correct": 48,
        "flagged_extra": 0,
        "accepted_deletion": 0,
        "groups_both_right": 24,
    }
    assert not wc.score(journal(wc, lambda row: True))["passed"]
    assert not wc.score(journal(wc, lambda row: False))["passed"]

    def miss(n, **where):
        chosen = sorted({r["group"] for r in wc.cases() if all(r[k] == v for k, v in where.items())})[:n]
        return wc.score(
            journal(wc, lambda r: r["flag"] != (r["group"] in chosen and all(r[k] == v for k, v in where.items())))
        )

    one = miss(1, style="concise", kind="extra")
    assert one["passed"] and one["by_style"]["concise"]["flagged_extra"] == 1
    assert not miss(2, style="concise", kind="extra")["passed"], "two complete replies with an extra flagged"
    assert not miss(2, style="verbose", kind="deletion")["passed"], "two deletions accepted"
    with pytest.raises(ValueError, match="Incomplete or mismatched"):
        wc.score(journal(wc, lambda row: row["flag"])[:-1])
