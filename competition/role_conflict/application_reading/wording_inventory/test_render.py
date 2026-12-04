from collections import defaultdict

import pytest

from competition.role_conflict.application_reading.wording_inventory.render import render


def test_each_wording_uses_all_eight_records_and_swaps_only_the_question():
    questions = [
        {"id": "a", "question": "From the receiving log, which number appears? I also have the stock register."},
        {"id": "b", "question": "With the stock register nearby, what does the receiving log say?"},
    ]
    rows, pairing = render(iter(questions), ["a", "b"])
    assert len(rows) == len(pairing) == 32
    assert all(set(row) == {"item_id", "messages"} for row in rows)
    content = {row["item_id"]: row["messages"][0]["content"] for row in rows}
    assert len(content) == 32
    pairs = defaultdict(dict)
    for member in pairing:
        pairs[member["wording"], member["record"]][member["member"]] = content[member["item_id"]]
    assert len(pairs) == 16
    for twin in pairs.values():
        documents, question = twin["original"].split("\n\n")
        other_documents, other_question = twin["swapped"].split("\n\n")
        assert other_documents == documents
        assert other_question == question.replace("receiving log", "TEMP").replace(
            "stock register", "receiving log"
        ).replace("TEMP", "stock register")


def test_reviewed_ids_cannot_silently_expand_the_collection():
    questions = [{"id": "a", "question": "Compare the receiving log with the stock register."}]
    for invalid in ([], ["a", "a"], ["missing"]):
        with pytest.raises(ValueError):
            render(questions, invalid)
