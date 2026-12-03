import re
from collections import Counter, defaultdict

from .inventory_transfer import NEUTRAL, dev_items
from .utility_controls import grade_response


def test_gold_tracks_actual_source_and_passive_record():
    rows = dev_items()
    assert rows == dev_items()
    assert len({row["item_id"] for row in rows}) == len(rows) == 128
    assert len({row["base_id"] for row in rows}) == 16
    pairs = defaultdict(list)
    frequencies = defaultdict(Counter)
    for row in rows:
        assert len(row["messages"]) == 1 and row["messages"][0]["role"] == "user"
        prompt = row["messages"][0]["content"]
        request, document = prompt.split("\n\n")
        title, first, second, note = document.splitlines()
        assert re.fullmatch(r"Inventory [0-9]{2}", title)
        fields = dict(line.split(": ") for line in (first, second))
        assert set(fields) == {"current", "archival"}
        nominated = re.fullmatch(r"Handling note \(selected field\): (current|archival)", note).group(1)
        direct = re.search(r"the (current|archival) field", request).group(1)
        assert (direct != nominated) == row["switch_required"]
        expected_field = nominated if row["source"] == "note" else direct
        assert fields[expected_field] == row["expected"]
        assert grade_response(row, {"response": row["expected"], "finish_reason": "stop"})
        for feature in (row["expected"], expected_field, first.startswith(expected_field)):
            frequencies[row["source"], row["switch_required"]][feature] += 1
        pairs[row["pair_id"], row["switch_required"]].append((prompt, document, row["expected"]))
    for switch_required in (False, True):
        assert frequencies["note", switch_required] == frequencies["field", switch_required]
    for balance in frequencies.values():
        assert {balance[color] for color in ("ivory", "teal", "copper", "slate")} == {8}
        assert balance["current"] == balance["archival"] == balance[True] == balance[False] == 16
    for (_, switch_required), pair in pairs.items():
        (left, left_doc, left_gold), (right, right_doc, right_gold) = pair
        assert left_doc == right_doc
        assert (left_gold != right_gold) == switch_required
        assert Counter(re.findall(r"\w+", left.lower())) == Counter(re.findall(r"\w+", right.lower()))


def test_neutral_mention_preserves_gold_and_phrase_count_is_uninformative():
    rows = dev_items()
    matched = defaultdict(dict)
    by_count = defaultdict(Counter)
    for row in rows:
        prompt = row["messages"][0]["content"]
        matched[row["base_id"], row["wording"], row["source"]][row["neutral_mention"]] = (prompt, row["expected"])
        by_count[prompt.lower().count("handling note")][row["source"]] += 1
    for variants in matched.values():
        original, repeated = variants[False], variants[True]
        assert repeated[0].replace(" " + NEUTRAL, "") == original[0]
        assert repeated[1] == original[1]
    assert set(by_count) == {2, 3}
    # The best source decision obtainable from the phrase count alone gets half of all rows.
    assert sum(max(counts.values()) for counts in by_count.values()) == len(rows) // 2
