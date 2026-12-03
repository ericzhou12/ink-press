"""Exercise the committed-file reader using two invented prompts and a matching invented key."""

import hashlib
import json

import pytest

from . import sealed_inputs


@pytest.fixture
def toy_files(tmp_path, monkeypatch):
    inputs = [{"messages": [{"role": "user", "content": word}]} for word in ("Kite", "Linen")]
    answers = [
        {
            "row": index,
            "prompt_sha256": hashlib.sha256(row["messages"][0]["content"].encode()).hexdigest(),
            "pair_id": "example",
            "base_id": "toy",
            "domain": "objects",
            "family": "lookup",
            "target": str(index),
            "expected": "blue",
            "condition": "anchor",
            "relation": "same",
        }
        for index, row in enumerate(inputs, 1)
    ]
    monkeypatch.setattr(sealed_inputs, "ROW_COUNT", 2)

    def write_files():
        paths = []
        for field, rows in (("INPUTS", inputs), ("ANSWERS", answers)):
            path = tmp_path / (field.lower() + ".jsonl")
            data = "".join(json.dumps(row) + "\n" for row in rows).encode()
            path.write_bytes(data)
            monkeypatch.setattr(sealed_inputs, field + "_SHA256", hashlib.sha256(data).hexdigest())
            paths.append(path)
        return paths

    return inputs, answers, write_files


def test_collection_needs_only_the_toy_input_and_preserves_ids_and_messages(toy_files):
    inputs, answers, write_files = toy_files
    inputs_path, answers_path = write_files()
    assert sealed_inputs.load_committed_inputs(inputs_path, answers_path) == answers
    answers_path.unlink()
    assert sealed_inputs.collector_items(inputs_path) == [
        {"item_id": answer["prompt_sha256"], "messages": row["messages"]}
        for row, answer in zip(inputs, answers, strict=True)
    ]


@pytest.mark.parametrize("which", (0, 1))
def test_exact_bytes_checked_for_both_files(toy_files, which):
    _, _, write_files = toy_files
    paths = write_files()
    paths[which].write_bytes(b" " + paths[which].read_bytes())  # Same parsed JSON, different bytes.
    with pytest.raises(ValueError, match="committed SHA-256"):
        sealed_inputs.load_committed_inputs(*paths)


@pytest.mark.parametrize(
    ("which", "change", "message"),
    [
        (0, lambda rows: rows.pop(), "2 rows"),
        (1, lambda rows: rows.pop(), "2 rows"),
        (0, lambda rows: rows[0]["messages"][0].update(role="assistant"), "plain user message"),
        (0, lambda rows: rows[1].update(messages=rows[0]["messages"]), "Duplicate prompt content hash"),
        (1, lambda rows: rows[0].update(row=2), "row number"),
        (1, lambda rows: rows[1].update(prompt_sha256=rows[0]["prompt_sha256"]), "hash disagrees"),
    ],
)
def test_even_hash_matching_files_must_pass_structural_checks(toy_files, which, change, message):
    inputs, answers, write_files = toy_files
    change((inputs, answers)[which])
    with pytest.raises(ValueError, match=message):
        sealed_inputs.load_committed_inputs(*write_files())
