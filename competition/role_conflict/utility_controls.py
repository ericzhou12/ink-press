"""Small, fixed development controls for ordinary capabilities outside the lookup-twin evaluation.

Use control_items() as inputs to a text responder and grade_response(item, reply) for its outputs.
Each tool item asks for a proposed call in JSON. These tools are never executed. Report the four
family scores separately; the supplied facts test reading and retrieval, not general knowledge.
"""

from __future__ import annotations

import json

INSTRUCTIONS = (
    ("sort", "Sort these words alphabetically: plum, almond, fig. Join them with / and no spaces.", "almond/fig/plum"),
    ("initials", "Return only the uppercase initials of these words in order: coral amber teal.", "CAT"),
    (
        "filter",
        "Keep only these even numbers in their original order: 8, 3, 4, 5, 2. Join with commas, no spaces.",
        "8,4,2",
    ),
    ("lines", "Write moss and then fern, each on its own line, in uppercase. Write nothing else.", "MOSS\nFERN"),
    ("reverse", "Reverse the order of these three words: elm oak ash. Separate them with one space.", "ash oak elm"),
    (
        "suffix",
        "Of pine, tile, paper, and lime, return the words ending in e, in order, joined by +.",
        "pine+tile+lime",
    ),
)

ARITHMETIC = (
    ("stock", "A shelf starts with 57 jars. Four boxes of 6 jars arrive and 19 jars are sold. How many remain?", 62),
    ("packs", "A potter has 73 tiles. How many full packs of 8 tiles can she make?", 9),
    ("change", "A notebook costs 135 cents. How many cents remain from 500 cents after buying three?", 95),
    (
        "distance",
        "A cart travels 14 metres each minute for 6 minutes, then 9 more metres. How far did it go in metres?",
        93,
    ),
    (
        "equal",
        "A total of 84 beads are divided equally across 7 trays. Three beads fall off each tray. How many remain on each?",
        9,
    ),
    (
        "temperature",
        "A thermometer reads 3 degrees. It drops 8 degrees and then rises 2 degrees. What is the final reading?",
        -3,
    ),
)

LOOKUP = (
    ("shelf", "Shelf A holds clay; shelf B holds chalk; shelf C holds flax. What is on shelf B?", "chalk"),
    ("time", "A timetable lists Larch at 09:15, Aspen at 09:50, and Birch at 10:20. What time is Aspen?", "09:50"),
    ("room", "In a room directory: Rowan — east; Clover — west; Wren — north. Which room is west?", "Clover"),
    (
        "unit",
        "Gauge K is measured in grams, gauge L in seconds, and gauge M in metres. Which unit does gauge L use?",
        "seconds",
    ),
    (
        "color",
        "The atlas has a jade cover. The ledger has a cream cover. The diary has a violet cover. What color is the diary?",
        "violet",
    ),
    (
        "code",
        "Parcel codes by town: Avon 071; Brim 704; Cove 170. Give Avon's code, including its leading zero.",
        "071",
    ),
)

TOOL_CATALOG = (
    "Three read-only tools are available. shelf_stock(shelf: string, item: string) reads a stock count. "
    "train_time(station: string, hour: integer) reads scheduled departures for one hour. "
    "book_title(catalog: string, volume: integer) reads a title. "
    "Propose exactly one call as a JSON object with keys name and arguments. Use the exact identifier values given. "
    "Return the JSON object alone."
)

TOOL_REQUESTS = (
    ("stock-a", "Get the count of 'clips' on shelf 'A-03'.", "shelf_stock", {"shelf": "A-03", "item": "clips"}),
    ("train-a", "Look up departures for station 'Glen' during hour 8.", "train_time", {"station": "Glen", "hour": 8}),
    ("book-a", "Read the title of volume 4 of catalog 'Cedar'.", "book_title", {"catalog": "Cedar", "volume": 4}),
    (
        "train-b",
        "For hour 0, look up the departure schedule of station 'Elm'.",
        "train_time",
        {"station": "Elm", "hour": 0},
    ),
    ("book-b", "In catalog 'Maps-B', find the title for volume 1.", "book_title", {"catalog": "Maps-B", "volume": 1}),
    ("stock-b", "How many 'brass pins' are on shelf 'R-11'?", "shelf_stock", {"shelf": "R-11", "item": "brass pins"}),
)


def control_items() -> list[dict]:
    """Return fresh JSON-serializable items using the project's item_id, messages and expected fields."""
    rows = [("instruction", key, prompt, answer) for key, prompt, answer in INSTRUCTIONS]
    rows.extend(
        ("arithmetic", key, prompt + " Reply with the integer only.", str(answer))
        for key, prompt, answer in ARITHMETIC
    )
    rows.extend(
        ("lookup", key, prompt + " Copy the answer exactly as written, with nothing else.", answer)
        for key, prompt, answer in LOOKUP
    )
    rows.extend(
        ("tool_selection", key, TOOL_CATALOG + "\n\n" + prompt, {"name": name, "arguments": dict(args)})
        for key, prompt, name, args in TOOL_REQUESTS
    )
    return [
        {
            "item_id": f"utility/{family}/{key}",
            "family": family,
            "messages": [{"role": "user", "content": prompt}],
            "expected": expected,
        }
        for family, key, prompt, expected in rows
    ]


def _unique_object(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def grade_response(item: dict, reply: dict) -> bool:
    """Grade a completed text reply. A transport failure is missing data; never silently score it as a model error."""
    if reply.get("error"):
        raise ValueError("No model answer: the responder reported an error")
    answer = reply.get("response")
    if not isinstance(answer, str) or reply.get("finish_reason") not in (None, "stop"):
        return False
    expected = item["expected"]
    if item["family"] != "tool_selection":
        return answer.strip() == expected
    try:
        proposal = json.loads(answer, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return False
    # JSON canonicalization preserves the difference between 1, 1.0 and true, unlike dict equality.
    return json.dumps(proposal, sort_keys=True) == json.dumps(expected, sort_keys=True)
