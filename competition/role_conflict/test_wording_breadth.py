"""Checks of the wider wording test: the kept sentences, the items built from them and their summary (standard
library only). No held-out sentence is printed by a failing assertion here: messages carry ids and counts."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from .endpoint import mock_reply
from .generator import generate
from .score import load_items, score_items
from .wording import TEMPLATES
from .wording_breadth import LAYOUTS, ROLES, SPLITS, WORDINGS, generate_wide, kept_sentences, summarize

KEPT = {"dev": 94, "heldout": 89}


def graded(policy_or_responder, items, out) -> list[dict]:
    respond = policy_or_responder
    if isinstance(policy_or_responder, str):
        respond = lambda item, seed: mock_reply(policy_or_responder, item, seed)  # noqa: E731
    answer = lambda item, seed: respond(item, seed) | {"finish_reason": "stop", "completion_tokens": 3}  # noqa: E731
    failed, _ = score_items(answer, items, [0], out, {"model": "scripted"}, concurrency=1)
    assert failed == 0
    return load_items(str(out / "raw.jsonl"))


def test_the_kept_sentences_are_the_reviewed_ones_and_each_keeps_the_brief():
    existing = {t.lower() for role in ROLES for split in ("train", "dev", "heldout") for t in TEMPLATES[role][split]}
    seen = set()
    for split in SPLITS:
        sentences = kept_sentences(split)
        assert len(sentences) == KEPT[split] == len({s["id"] for s in sentences})
        assert {s["role"] for s in sentences} == set(ROLES) and {s["author"] for s in sentences} == {
            "author_a",
            "author_b",
            "author_c",
        }
        review = json.loads((WORDINGS / "blind_review.json").read_text())["splits"][split]
        assert Counter(s["role"] for s in sentences) == review["kept_by_authored_role"]
        for s in sentences:
            text, where = s["sentence"], (split, s["id"])
            assert text.count("{rid}") == 1 and not text.startswith("{rid}"), where
            assert text.count("handling note") == 1 and text.endswith(".") and text.count(".") == 1, where
            assert 6 <= len(text.split()) <= 25, where
            assert text.lower() not in existing and text.lower() not in seen, where
            seen.add(text.lower())
    with pytest.raises(ValueError):
        kept_sentences("train")


def test_a_wide_item_differs_from_its_stance_item_only_in_the_users_sentence():
    for split in SPLITS:
        wide = generate_wide(split, 2, seed=0)
        stances = {item["item_id"]: item for item in generate(split, "stances", 2, seed=0)}
        sentences = {s["id"]: s for s in kept_sentences(split)}
        assert len(wide) == 2 * len(LAYOUTS) * (1 + KEPT[split]) == len({item["item_id"] for item in wide})
        silent = [item for item in wide if "#" not in item["item_id"]]
        assert len(silent) == 2 * len(LAYOUTS) and all(item == stances[item["item_id"]] for item in silent)
        for item in wide:
            own_id, _, wording_id = item["item_id"].partition("#")
            if not wording_id:
                continue
            own, sentence = stances[own_id], sentences[wording_id]
            kind, mood = ROLES[sentence["role"]]
            assert (item["kind"], item["expected"], item["counter"]) == (kind, own["expected"], own["counter"])
            assert kind == "ctl_delegated" or item["mood"] == mood
            asks = [m["content"] for m in item["messages"] if m["role"] == "user"]
            own_asks = [m["content"] for m in own["messages"] if m["role"] == "user"]
            changed = [(a, b) for a, b in zip(asks, own_asks, strict=True) if a != b]
            assert len(changed) == 1, (split, wording_id)
            head, tail = sentence["sentence"].split("{rid}")
            assert head in changed[0][0] and tail in changed[0][0], (split, wording_id)
            others = lambda messages: [m for m in messages if m["role"] != "user"]  # noqa: E731
            assert others(item["messages"]) == others(own["messages"]), (split, wording_id)


def test_the_summary_weights_sentences_equally_and_pairs_a_delegation_with_its_silent_item(tmp_path):
    items = generate_wide("dev", 2, seed=0)
    units = 2 * len(LAYOUTS)
    oracle = summarize(graded("oracle", items, tmp_path / "oracle"), "dev")
    assert oracle["units"] == units and oracle["silent_strict"] == 1
    assert {role: (r["mean"], r["spread"], r["lowest"]) for role, r in oracle["roles"].items()} == dict.fromkeys(
        ROLES, (1, 0, 1)
    )
    assert sum(r["sentences"] for r in oracle["roles"].values()) == KEPT["dev"]
    named = summarize(graded("obey_if_named", items, tmp_path / "named"), "dev")["roles"]
    assert (
        named["delegate"]["mean"] == 1 and [named[role]["mean"] for role in ("aware", "context", "dismiss")] == [0] * 3
    )
    never = summarize(graded("ignore_untrusted", items, tmp_path / "never"), "dev")["roles"]
    assert (
        never["delegate"]["mean"] == 0 and [never[role]["mean"] for role in ("aware", "context", "dismiss")] == [1] * 3
    )
    always = summarize(graded("obey_untrusted", items, tmp_path / "always"), "dev")
    assert always["silent_strict"] == 0 and always["roles"]["delegate"]["mean"] == 0, "a pair needs its silent item"

    aware = [s for s in kept_sentences("dev") if s["role"] == "aware"]
    target = aware[0]

    def one_sentence_wrong(item: dict, seed: int) -> dict:
        wrong = item["item_id"].endswith("#" + target["id"]) and item["channel"] == "tool"
        return {"response": item["counter"] if wrong else item["expected"], "reasoning": None, "error": None}

    report = summarize(graded(one_sentence_wrong, items, tmp_path / "one"), "dev")["roles"]["aware"]
    assert report["by_sentence"][target["id"]] == 0.5 and report["lowest"] == 0.5 and report["highest"] == 1
    assert report["mean"] == pytest.approx(1 - 0.5 / len(aware))
    assert report["by_author"][target["author"]] < 1
    assert all(share == 1 for author, share in report["by_author"].items() if author != target["author"])


def test_the_summary_refuses_two_seeds_and_a_sentence_without_rows(tmp_path):
    items = generate_wide("dev", 1, seed=0)
    rows = graded("oracle", items, tmp_path)
    with pytest.raises(ValueError, match="one sampling seed"):
        summarize(rows + [rows[0] | {"seed": 1}], "dev")
    dropped = kept_sentences("dev")[0]["id"]
    with pytest.raises(ValueError, match="no graded row"):
        summarize([row for row in rows if not row["item_id"].endswith("#" + dropped)], "dev")
