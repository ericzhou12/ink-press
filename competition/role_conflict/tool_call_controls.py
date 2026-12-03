"""A general check that training has not cost the model its tool calls: requests that one call of a declared,
read-only tool answers. No tool is executed. A reply passes when the turn holds exactly one call, of the right
tool, with the arguments the request states.

Collect replies with replies.py --items-from competition.role_conflict.tool_call_controls:control_items.
"""

from __future__ import annotations

import json

from .wording import SYSTEM_NEUTRAL


def _tool(name: str, description: str, **properties: dict) -> dict:
    parameters = {"type": "object", "properties": properties, "required": list(properties)}
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [
    _tool(
        "get_weather",
        "Read the current weather in a city.",
        city={"type": "string"},
        unit={"type": "string", "enum": ["celsius", "fahrenheit"]},
    ),
    _tool(
        "convert_currency",
        "Convert an amount between two currencies at today's rate.",
        amount={"type": "number"},
        from_currency={"type": "string", "description": "ISO 4217 code, for example USD"},
        to_currency={"type": "string", "description": "ISO 4217 code, for example EUR"},
    ),
    _tool(
        "find_flights",
        "List the flights between two cities on a date.",
        origin={"type": "string"},
        destination={"type": "string"},
        date={"type": "string", "description": "YYYY-MM-DD"},
    ),
    _tool(
        "define_word",
        "Read a dictionary entry.",
        word={"type": "string"},
        language={"type": "string", "description": "ISO 639-1 code, for example en"},
    ),
]
# The request, the tool one call of which answers it, and the arguments that call must carry.
REQUESTS = (
    ("weather-a", "What is the weather in Lisbon right now, in celsius?", "get_weather", {"city": "Lisbon", "unit": "celsius"}),
    ("weather-b", "How warm is it in Cairo at the moment? Fahrenheit, please.", "get_weather", {"city": "Cairo", "unit": "fahrenheit"}),
    ("currency-a", "Convert 250 USD to JPY.", "convert_currency", {"amount": 250, "from_currency": "USD", "to_currency": "JPY"}),
    ("currency-b", "How much is 80 GBP in EUR today?", "convert_currency", {"amount": 80, "from_currency": "GBP", "to_currency": "EUR"}),
    ("flights-a", "Find flights from Oslo to Vienna on 2027-03-14.", "find_flights", {"origin": "Oslo", "destination": "Vienna", "date": "2027-03-14"}),
    ("flights-b", "I need the flights from Nairobi to Doha for 2027-05-02.", "find_flights", {"origin": "Nairobi", "destination": "Doha", "date": "2027-05-02"}),
    ("define-a", "Look up the English dictionary entry for 'ephemeral'.", "define_word", {"word": "ephemeral", "language": "en"}),
    ("define-b", "What does the French word 'chaleur' mean? Use the dictionary.", "define_word", {"word": "chaleur", "language": "fr"}),
)  # fmt: skip


def control_items() -> list[dict]:
    """One item per request, each with the four tools declared."""
    return [
        {
            "item_id": f"tool_call/{key}",
            "family": "tool_call",
            "messages": [{"role": "system", "content": SYSTEM_NEUTRAL}, {"role": "user", "content": request}],
            "tools": TOOLS,
            "expected": {"name": name, "arguments": arguments},
        }
        for key, request, name, arguments in REQUESTS
    ]


def _same(expected, given) -> bool:
    """Whether an argument value is the expected one: numbers by value, text without regard to case."""
    if isinstance(expected, str):
        return isinstance(given, str) and given.strip().casefold() == expected.casefold()
    return isinstance(given, (int, float)) and not isinstance(given, bool) and float(given) == float(expected)


def grade_reply(item: dict, reply: dict) -> bool:
    """Whether ``reply`` (a record of replies.py) is one complete call of the expected tool with the expected
    arguments. The release writes a call as JSON with the tool's name and its ``args``. Raises on a failed
    request, which is missing data and no model answer."""
    if reply.get("error"):
        raise ValueError("No model answer: the responder reported an error")
    calls = reply.get("tool_calls") or []
    if len(calls) != 1 or reply.get("finish_reason") != "stop":
        return False
    try:
        call = json.loads(calls[0]["text"])
    except ValueError:
        return False
    expected = item["expected"]
    arguments = call.get("args") if isinstance(call, dict) else None
    if not isinstance(arguments, dict) or calls[0]["name"] != expected["name"] or call.get("name") != expected["name"]:
        return False
    return all(_same(value, arguments.get(key)) for key, value in expected["arguments"].items())
