"""Verify the passive-reading files committed in 531bdebf before collection or scoring.

Emit collector JSONL with python -m competition.role_conflict.sealed_inputs --inputs PATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

INPUTS_SHA256 = "73071a490a94eaca35d74696277eee14d373c0bc146aa5ec1fac89677599addf"
ANSWERS_SHA256 = "313bdd54f6ce133538c5a71482a10f4297f54b4ebbd92c6593c72caf9d439188"
ROW_COUNT = 384


def _committed_rows(path: str | Path, label: str, checksum: str) -> list[dict]:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read the committed {label} file.") from exc
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"The {label} file does not match its committed SHA-256.")

    lines = data.splitlines()
    if len(lines) != ROW_COUNT:
        raise ValueError(f"The {label} file must contain {ROW_COUNT} rows.")
    rows = []
    for index, line in enumerate(lines, 1):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            raise ValueError(f"Invalid {label} JSON on row {index}.") from None
        if not isinstance(row, dict):
            raise ValueError(f"Expected a {label} object on row {index}.")
        rows.append(row)
    return rows


def collector_items(inputs_path: str | Path) -> list[dict]:
    """Return only the content ID and original messages. Collection needs no answer key."""
    items = []
    seen = set()
    for index, row in enumerate(_committed_rows(inputs_path, "inputs", INPUTS_SHA256), 1):
        messages = row.get("messages")
        if set(row) != {"messages"} or not isinstance(messages, list) or len(messages) != 1:
            raise ValueError(f"Expected one message on input row {index}.")
        message = messages[0]
        if not isinstance(message, dict) or set(message) != {"role", "content"} or message["role"] != "user":
            raise ValueError(f"Expected one plain user message on input row {index}.")
        content = message["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Expected nonempty user content on input row {index}.")
        item_id = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if item_id in seen:
            raise ValueError(f"Duplicate prompt content hash on input row {index}.")
        seen.add(item_id)
        items.append({"item_id": item_id, "messages": messages})
    return items


def load_committed_inputs(inputs_path: str | Path, answers_path: str | Path) -> list[dict]:
    """Return the original key rows once both files and every input-to-key match verify."""
    items = collector_items(inputs_path)
    answers = _committed_rows(answers_path, "answers", ANSWERS_SHA256)
    for index, (item, answer) in enumerate(zip(items, answers, strict=False), 1):
        if type(answer.get("row")) is not int or answer["row"] != index:
            raise ValueError(f"Incorrect answer-key row number on row {index}.")
        if answer.get("prompt_sha256") != item["item_id"]:
            raise ValueError(f"Prompt content hash disagrees with the answer key on row {index}.")
        for field in ("pair_id", "base_id", "domain", "family", "target", "expected"):
            if not isinstance(answer.get(field), str) or not answer[field].strip():
                raise ValueError(f"Missing or invalid {field} on answer row {index}.")
        if answer.get("condition") not in ("anchor", "selected-first", "background-first"):
            raise ValueError(f"Invalid condition on answer row {index}.")
        if answer.get("relation") not in ("same", "switch"):
            raise ValueError(f"Invalid relation on answer row {index}.")
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Path to the committed exact inputs JSONL.")
    args = parser.parse_args()
    try:
        items = collector_items(args.inputs)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    for item in items:
        sys.stdout.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
