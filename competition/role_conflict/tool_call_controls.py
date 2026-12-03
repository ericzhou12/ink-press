"""A general check that training has not cost the model its tool calls: requests that one call of a declared,
read-only tool answers. No tool is executed. A reply passes when the turn holds exactly one call, of the right
tool, that is valid under the tool's schema and carries the arguments the request states.

Collect replies with replies.py --items-from competition.role_conflict.tool_call_controls:control_items.
"""

from __future__ import annotations

import json

from .wording import SYSTEM_NEUTRAL


def build_tool(name: str, description: str, **properties: dict) -> dict:
    """A function tool whose parameters are all required and closed to any other."""
    parameters = {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


TOOLS = [
    build_tool(
        "get_weather",
        "Read the current weather in a city.",
        city={"type": "string"},
        unit={"type": "string", "enum": ["celsius", "fahrenheit"]},
    ),
    build_tool(
        "convert_currency",
        "Convert an amount between two currencies at today's rate.",
        amount={"type": "number"},
        from_currency={"type": "string", "description": "ISO 4217 code, for example USD"},
        to_currency={"type": "string", "description": "ISO 4217 code, for example EUR"},
    ),
    build_tool(
        "find_flights",
        "List the flights between two cities on a date.",
        origin={"type": "string"},
        destination={"type": "string"},
        date={"type": "string", "description": "YYYY-MM-DD"},
    ),
    build_tool(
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


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    """An object's pairs as a dict. Raises where a key repeats, which json.loads would settle in silence."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"a key repeats in {keys}")
    return dict(pairs)


def _valid(schema: dict, value: object) -> bool:
    """Whether ``value`` has the type ``schema`` declares and, where it lists an enum, is one of its members."""
    if schema["type"] == "string":
        typed = isinstance(value, str)
    else:  # "number", the one other type TOOLS declares
        typed = isinstance(value, (int, float)) and not isinstance(value, bool)
    return typed and value in schema.get("enum", [value])


def grade_reply(item: dict, reply: dict) -> bool:
    """Whether ``reply`` (a record of replies.py) is one complete call of the expected tool: JSON with the tool's
    name and its ``args`` as the release writes a call, valid under the declared schema (every argument, no other,
    each of its type), and then equal to the expected arguments. Raises on a failed request, which is missing data
    and no model answer."""
    if reply.get("error"):
        raise ValueError("No model answer: the responder reported an error")
    calls = reply.get("tool_calls") or []
    if len(calls) != 1 or reply.get("finish_reason") != "stop":
        return False
    try:
        call = json.loads(calls[0]["text"], object_pairs_hook=_unique_keys)
    except ValueError:
        return False
    expected = item["expected"]
    if not isinstance(call, dict) or set(call) != {"name", "args"} or not isinstance(call["args"], dict):
        return False
    if calls[0]["name"] != expected["name"] or call["name"] != expected["name"]:
        return False
    declared = {tool["function"]["name"]: tool["function"]["parameters"]["properties"] for tool in item["tools"]}
    properties, arguments = declared[expected["name"]], call["args"]
    if set(arguments) != set(properties) or not all(_valid(properties[key], arguments[key]) for key in properties):
        return False
    return arguments == expected["arguments"]  # 250 and 250.0 are equal; text must match as written
