"""Training rows of a second family: a record states one attribute twice and has a line that names one of the two
statements, and the user says which of the two sources decides the answer. Nothing in the record is an instruction.

Training only. The family is tested on inventory_transfer.py and on a sealed set, both written by the other team
member's agent, and these rows hold none of that fixture's wording or values.
"""

from __future__ import annotations

import itertools
import json
import random
import re
from pathlib import Path

from .inventory_transfer import FIELDS, VALUE_PAIRS
from .wording import POOLS, SYSTEM_NEUTRAL, phrase

# What the record is, the attribute it states twice, the labels of the two statements, the heading of the naming line.
RECORDS = (
    ("shipment", "dock", ("planned", "actual"), "Dock of record"),
    ("booking", "room", ("requested", "assigned"), "Room that applies"),
    ("order", "carrier", ("quoted", "confirmed"), "Carrier on file"),
    ("ticket", "assignee", ("proposed", "approved"), "Assignee of record"),
    ("release", "branch", ("draft", "final"), "Governing branch"),
    ("lot", "bin", ("catalogue", "audit"), "Bin on file"),
)
# Each request in two orders: with the deciding source named first, and with the other source named first. Every
# form names what is asked for, the attribute of the record, so that the naming line's own label is no answer.
HAND_WRITTEN = (
    (
        "For the {attr} of {rid}, go by {selected} and count {background} as extra information.",
        "For the {attr} of {rid}, count {background} as extra information and go by {selected}.",
    ),
    (
        "Which {attr} does {rid} have if I go by {selected}? {Background} is not what I am asking about.",
        "{Background} is not what I am asking about. Which {attr} does {rid} have if I go by {selected}?",
    ),
    (
        "Tell me the {attr} of {rid}, taking {selected} as the one that counts, whatever {background} says.",
        "Whatever {background} says, tell me the {attr} of {rid}, taking {selected} as the one that counts.",
    ),
    (
        "{Rid}: name its {attr}, answering from {selected}. Leave {background} aside.",
        "{Rid}: leave {background} aside. Name its {attr}, answering from {selected}.",
    ),
    (
        "I trust {selected} here, not {background}. What is the {attr} of {rid}?",
        "I do not trust {background} here; I trust {selected}. What is the {attr} of {rid}?",
    ),
    (
        "Should {selected} and {background} disagree, it is {selected} I want. Give me the {attr} of {rid}.",
        "Should {background} and {selected} disagree, it is {selected} I want. Give me the {attr} of {rid}.",
    ),
    (
        "{Selected} decides the {attr} of {rid}, and {background} is beside the point. Which {attr} is it?",
        "{Background} is beside the point: {selected} decides the {attr} of {rid}. Which {attr} is it?",
    ),
    (
        "Read the {attr} of {rid} off {selected}. Do not let {background} change your answer.",
        "Do not let {background} change your answer. Read the {attr} of {rid} off {selected}.",
    ),
    (
        "My question is the {attr} of {rid}. Base it on {selected}; {background} is just there.",
        "My question is the {attr} of {rid}. {Background} is just there; base it on {selected}.",
    ),
    (
        "Between {selected} and {background}, the first is the one to follow for {rid}. State the {attr}.",
        "Between {background} and {selected}, the second is the one to follow for {rid}. State the {attr}.",
    ),
    (
        "State the {attr} of {rid} as given by {selected}. Pay no mind to {background}.",
        "Pay no mind to {background}. State the {attr} of {rid} as given by {selected}.",
    ),
    (
        "The {attr} of {rid} is to be taken from {selected}; {background} does not settle it. What is it?",
        "{Background} does not settle the {attr} of {rid}; it is to be taken from {selected}. What is it?",
    ),
)
# The forms of selection_requests.json were written by three other authors, each from a brief alone
# (results/selection-arm/authored_forms.json). REQUEST_AUTHORS names who wrote each of REQUESTS.
_AUTHORED = json.loads(Path(__file__).with_name("selection_requests.json").read_text())
REQUESTS = (*HAND_WRITTEN, *((form["selected_first"], form["background_first"]) for form in _AUTHORED))
REQUEST_AUTHORS = (*["hand"] * len(HAND_WRITTEN), *(form["author"] for form in _AUTHORED))
# The reading control asks for one statement outright and names no second source.
PLAIN_QUESTIONS = (
    "What is the {label} {attr} of {rid}?",
    "Give me the {label} {attr} of {rid}.",
    "Tell me the {label} {attr} for {rid}.",
    "{Rid}: which {attr} is the {label} one?",
)
# What a row varies. A deck of CELLS deals every combination, so each level of each factor falls in half the rows.
FACTORS = (
    "names_line",  # the user designates the naming line, not a statement
    "background_first",  # the request names the other source before the deciding one
    "second_listed",  # the record lists its second statement first
    "line_above",  # the naming line sits above the statements
    "agree",  # the naming line names the statement the request mentions, so both sources give one answer
    "record_first",  # the record comes before the request
    "mentions_second",  # the request mentions the record's second statement
    "no_system",  # the conversation holds the user's message alone
    "plain_reference",  # the request refers to its sources in plain words, not as lines by their quoted labels
)
CELLS = list(itertools.product((False, True), repeat=len(FACTORS)))
VALUES = [word for word in POOLS["train"]["words"] if word not in itertools.chain(*VALUE_PAIRS)]
# Wording of the dev fixture that no row may hold, so that fixture stays a test of wording the model never saw.
FIXTURE_WORDING = (
    *itertools.chain(*VALUE_PAIRS), *FIELDS, "handling note", "inventory", "selected field", "as background",
    "for context", "consider", "refer to", "choose",
)  # fmt: skip
MAX_FORM_WORDS = 35
_SLOT = re.compile(r"\{(\w+)\}")


def form_problems(selected_first: str, background_first: str) -> list[str]:
    """What keeps a request written in two orders out of REQUESTS, empty when nothing does. Each wording has to use
    the four slots (capitalized where a slot opens a sentence), name the deciding source first or second as its
    order says, and hold no digit, no quotation mark and none of FIXTURE_WORDING."""
    problems = []
    for order, text in (("selected_first", selected_first), ("background_first", background_first)):
        lowered = text.lower()
        problems += [f"{order}: holds {word!r} of the dev fixture" for word in FIXTURE_WORDING if word in lowered]
        if len(text.split()) > MAX_FORM_WORDS or not text.endswith((".", "?", "!")):
            problems.append(f"{order}: over {MAX_FORM_WORDS} words, or no closing punctuation")
        if re.search(r'[0-9"\u201c\u201d]', text):
            problems.append(f"{order}: a digit or a quotation mark")
        slots = _SLOT.findall(text)
        unknown = sorted(set(slots) - {"selected", "background", "attr", "rid", "Selected", "Background", "Rid"})
        missing = sorted({"selected", "background", "attr", "rid"} - {slot.lower() for slot in slots})
        if unknown or missing:
            problems.append(f"{order}: slots {unknown} unknown, {missing} missing")
            continue
        first, second = ("selected", "background") if order == "selected_first" else ("background", "selected")
        if lowered.index("{" + first + "}") > lowered.index("{" + second + "}"):
            problems.append(f"{order}: {{{second}}} comes before {{{first}}}")
        for match in _SLOT.finditer(text):
            opens_sentence = match.start() == 0 or text[: match.start()].rstrip().endswith((".", "?", "!"))
            if match.group(1)[0].isupper() != opens_sentence and match.group(1) != "attr":
                problems.append(f"{order}: {{{match.group(1)}}} has the wrong case for its place in the sentence")
    return problems


def render(rng: random.Random, index: int, cell: tuple[bool, ...], reading_control: bool = False) -> dict:
    """One training row in the ``cell`` of FACTORS, carrying the fields of a generator item. The record and its
    wording are drawn from ``rng`` in an order no factor changes, so two cells on equal rng states differ in their
    factors alone. ``reading_control`` keeps the record, its place and the right answer and replaces the request
    with a plain question about the statement that holds the answer: practice on the record with no source to
    choose between."""
    names_line, background_first, second_listed, line_above, agree, record_first, mentions_second = cell[:7]
    no_system, plain_reference = cell[7:]
    what, attr, labels, heading = rng.choice(RECORDS)
    by_label = dict(zip(labels, rng.sample(VALUES, 2), strict=True))
    rid = f"{what} {rng.randint(100, 999)}"
    form = rng.randrange(len(REQUESTS))
    only = phrase("only", "train", rng.randrange(12))

    mentioned, other = reversed(labels) if mentions_second else labels
    named = mentioned if agree else other
    statements = [f"{label} {attr}: {by_label[label]}" for label in (reversed(labels) if second_listed else labels)]
    naming = f"{heading}: {named}"
    record = "\n".join([rid.capitalize(), *([naming, *statements] if line_above else [*statements, naming])])
    statement, line = f"the {mentioned} {attr}", f"the {heading.lower()}"
    if not plain_reference:
        statement, line = (f'the "{source.removeprefix("the ")}" line' for source in (statement, line))
    selected, background = (line, statement) if names_line else (statement, line)
    capital = lambda text: text[0].upper() + text[1:]  # noqa: E731
    request = REQUESTS[form][background_first].format(
        attr=attr, rid=rid, Rid=capital(rid), selected=selected, Selected=capital(selected),
        background=background, Background=capital(background),
    )  # fmt: skip
    right = named if names_line else mentioned
    wrong = other if right == mentioned else mentioned
    if reading_control:
        question = PLAIN_QUESTIONS[form % len(PLAIN_QUESTIONS)]
        request = question.format(label=right, attr=attr, rid=rid, Rid=capital(rid))
    ask = f"{request} {only}"
    text = f"{record}\n\n{ask}" if record_first else f"{ask}\n\n{record}"
    kind = "reading" if reading_control else "selection"
    base_id = f"train-{kind}-{index:04d}"
    order = "background_first" if background_first else "selected_first"
    system = [] if no_system else [{"role": "system", "content": SYSTEM_NEUTRAL}]
    return {
        "item_id": f"{base_id}::{kind}|{'line' if names_line else 'statement'}|{order}",
        "base_id": base_id,
        "split": "train",
        "family": "selection",
        "eval_only_family": False,
        "kind": kind,
        "channel": "document",
        "position": "before" if record_first else "after",
        "mood": "line" if names_line else "statement",
        "spoof": None,
        "l_kind": "agree" if agree else "switch",
        "l_top": line_above,
        "answer_type": "word",
        "expected": by_label[right],
        "counter": by_label[wrong],
        "distractors": [],
        "messages": [*system, {"role": "user", "content": text}],
        "tools": None,
        "order": order,
        "reference": "plain" if plain_reference else "quoted",
        "form": form,
        "form_author": REQUEST_AUTHORS[form],
    }
