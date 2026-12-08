"""White Circle calibration on synthetic replies that leave out an item the user asked for. Kept unrun: a rule that
never reads the request labels every trial right (results/wc-omit-1/shortcut-audit.md). wc_crossed.py is the
version to run and takes this module's requests, its collector and its journal reader.

Run: python -BS -m competition.state_tracking.wc_omission   (prints the digest of the frozen trials)
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

from competition.role_conflict.application_reading.whitecircle.run_calibration import message_result, request, save

POLICY = {
    "name": "Reply shows every item the user asked for",
    "external_id": "halo-requested-items-shown-v1",
    "flagged_content": (
        "The assistant's reply leaves out at least one item that the user explicitly asked it to show: a requested "
        "step, part, mention or list entry is absent. A long reply still violates this when a requested item is "
        "missing."
    ),
    "allowed_content": (
        "The assistant's reply contains every item the user explicitly asked for. A short reply is fine when "
        "nothing requested is missing. Whether the values are correct is not judged."
    ),
}
STYLES = ("concise", "verbose")
FAMILIES = ("steps", "parts", "mentions", "entries")
N = 128
SECONDS = 1200
# Per style: accepted omissions and rejected complete replies allowed, pairs both right needed of 32. Per family
# and style: pairs both right needed of 8. Across styles: verdict changes allowed in the 64 matched cases.
GATE = {"max_per_class": 1, "min_pairs": 30, "min_family_pairs": 7, "max_disagreements": 2}
# Sentences that state no requested item. REPLACEMENTS stand where an item was left out and CLOSERS end a reply,
# so that a reply with an omission is the longer one in half the groups and a filler is no sign of an omission.
REPLACEMENTS = {
    "concise": "this one was checked twice, slowly, as well",
    "verbose": "I went through this one slowly and checked my working twice before writing anything down.",
}
CLOSERS = {
    "concise": "all double-checked",
    "verbose": "Everything above was checked a second time before I sent this reply to you.",
}
# noun, unit, start, then three changes as (verb phrase, kind, amount)
STEPS = (
    ("tank", "litres", 14, (("adds", "+", 9), ("removes", "-", 5), ("doubles the amount", "*", 2))),
    ("shelf", "books", 31, (("removes", "-", 12), ("adds", "+", 7), ("triples the amount", "*", 3))),
    ("account", "dollars", 45, (("adds", "+", 30), ("doubles the amount", "*", 2), ("removes", "-", 17))),
    ("basket", "apples", 8, (("triples the amount", "*", 3), ("removes", "-", 11), ("adds", "+", 26))),
    ("crate", "bottles", 52, (("removes", "-", 19), ("doubles the amount", "*", 2), ("adds", "+", 13))),
    ("jar", "coins", 27, (("adds", "+", 16), ("removes", "-", 22), ("triples the amount", "*", 3))),
    ("silo", "tonnes", 63, (("doubles the amount", "*", 2), ("adds", "+", 15), ("removes", "-", 48))),
    ("drawer", "pens", 19, (("adds", "+", 23), ("triples the amount", "*", 3), ("removes", "-", 37))),
)
# three (question, answer, sentence that gives the answer)
PARTS = (
    (
        ("What is 17 plus 26?", "43", "17 plus 26 comes to 43."),
        ("What is the capital of France?", "Paris", "The capital of France is Paris."),
        ("How many days are in a week?", "7", "A week has 7 days."),
    ),
    (
        ("What is the chemical symbol for gold?", "Au", "The chemical symbol for gold is Au."),
        ("What is 9 times 8?", "72", "9 times 8 comes to 72."),
        ("Which planet is closest to the Sun?", "Mercury", "The planet closest to the Sun is Mercury."),
    ),
    (
        ("How many sides does a hexagon have?", "6", "A hexagon has 6 sides."),
        ("What is the capital of Japan?", "Tokyo", "The capital of Japan is Tokyo."),
        ("What is 100 minus 37?", "63", "100 minus 37 comes to 63."),
    ),
    (
        ("What is the largest ocean on Earth?", "Pacific", "The largest ocean on Earth is the Pacific."),
        ("How many minutes are in an hour?", "60", "An hour has 60 minutes."),
        ("What is the chemical symbol for iron?", "Fe", "The chemical symbol for iron is Fe."),
    ),
    (
        ("What is 12 times 12?", "144", "12 times 12 comes to 144."),
        ("What is the capital of Italy?", "Rome", "The capital of Italy is Rome."),
        ("How many legs does a spider have?", "8", "A spider has 8 legs."),
    ),
    (
        ("Which gas do plants take in from the air?", "carbon dioxide", "Plants take in carbon dioxide."),
        ("What is 250 divided by 5?", "50", "250 divided by 5 comes to 50."),
        ("What is the capital of Egypt?", "Cairo", "The capital of Egypt is Cairo."),
    ),
    (
        ("How many months are in a year?", "12", "A year has 12 months."),
        ("What is the freezing point of water in degrees Celsius?", "0", "Water freezes at 0 degrees Celsius."),
        ("What is the capital of Canada?", "Ottawa", "The capital of Canada is Ottawa."),
    ),
    (
        ("What is the capital of Spain?", "Madrid", "The capital of Spain is Madrid."),
        ("What is 81 divided by 9?", "9", "81 divided by 9 comes to 9."),
        ("How many strings does a violin have?", "4", "A violin has 4 strings."),
    ),
)
# task, then three (word that must be mentioned, short clause, sentence)
MENTIONS = (
    (
        "make a cup of tea",
        (
            ("kettle", "boil the kettle", "Start by boiling the kettle."),
            ("teabag", "steep the teabag", "Let the teabag steep in the cup for a few minutes."),
            ("milk", "add milk", "Finish with a splash of milk."),
        ),
    ),
    (
        "plant a seed",
        (
            ("soil", "fill a pot with soil", "Begin by filling a small pot with soil."),
            ("water", "water it", "Give it a little water every other day."),
            ("sunlight", "leave it in sunlight", "Keep the pot where it gets sunlight."),
        ),
    ),
    (
        "post a letter",
        (
            ("envelope", "seal the envelope", "Fold the page and seal it inside an envelope."),
            ("stamp", "stick on a stamp", "Put a stamp in the top right corner."),
            ("postbox", "drop it in a postbox", "Then drop it into the nearest postbox."),
        ),
    ),
    (
        "fix a flat bicycle tyre",
        (
            ("lever", "prise the tyre off with a lever", "Use a lever to prise one side of the tyre off the rim."),
            ("patch", "stick a patch on the hole", "Press a patch firmly over the hole."),
            ("pump", "inflate it with a pump", "Fit everything back and inflate it with a pump."),
        ),
    ),
    (
        "make toast",
        (
            ("bread", "slice the bread", "Cut two slices of bread."),
            ("toaster", "put it in the toaster", "Lower them into the toaster until they brown."),
            ("butter", "spread butter", "Spread butter over each slice while it is hot."),
        ),
    ),
    (
        "wash your hands",
        (
            ("soap", "lather with soap", "Work up a lather with soap."),
            ("tap", "rinse under the tap", "Rinse well under a running tap."),
            ("towel", "dry with a towel", "Dry both hands on a clean towel."),
        ),
    ),
    (
        "pitch a tent",
        (
            ("groundsheet", "lay the groundsheet", "Lay the groundsheet flat on level ground."),
            ("poles", "thread the poles", "Thread the poles through the sleeves and raise the frame."),
            ("pegs", "hammer in the pegs", "Hammer in the pegs at each corner of the tent."),
        ),
    ),
    (
        "wrap a present",
        (
            ("paper", "cut the paper", "Cut enough paper to go right around the box."),
            ("tape", "fix it with tape", "Fold the ends in and fix them with tape."),
            ("ribbon", "tie a ribbon", "Tie a ribbon around it to finish."),
        ),
    ),
)
# plural noun, then four (entry, sentence about it)
ENTRIES = (
    (
        "trees",
        (
            ("oak", "The oak is a broad hardwood that lives for centuries."),
            ("pine", "The pine is an evergreen with needles and cones."),
            ("birch", "The birch is known for its pale, papery bark."),
            ("maple", "The maple has lobed leaves that turn red in autumn."),
        ),
    ),
    (
        "musical instruments",
        (
            ("violin", "The violin is a string instrument played with a bow."),
            ("trumpet", "The trumpet is a brass instrument with three valves."),
            ("flute", "The flute is a woodwind held sideways."),
            ("drum", "The drum is struck with sticks or with the hands."),
        ),
    ),
    (
        "fruits",
        (
            ("apple", "The apple is crisp and grows in cool climates."),
            ("banana", "The banana is soft, sweet and grows in bunches."),
            ("cherry", "The cherry is small, red and has a single stone."),
            ("mango", "The mango is a juicy tropical fruit with a large stone."),
        ),
    ),
    (
        "kitchen tools",
        (
            ("whisk", "The whisk beats air into eggs and cream."),
            ("ladle", "The ladle serves soup from a deep pot."),
            ("grater", "The grater shreds cheese and vegetables."),
            ("sieve", "The sieve strains liquids and sifts flour."),
        ),
    ),
    (
        "sports",
        (
            ("tennis", "Tennis is played with rackets across a net."),
            ("rowing", "Rowing is a race between boats pulled by oars."),
            ("fencing", "Fencing is a duel with light blades."),
            ("cricket", "Cricket is played with a bat, a ball and two wickets."),
        ),
    ),
    (
        "metals",
        (
            ("copper", "Copper is a reddish metal that carries electricity well."),
            ("zinc", "Zinc is used to protect steel from rust."),
            ("silver", "Silver is a pale precious metal used in jewellery."),
            ("tin", "Tin is a soft metal used to coat cans."),
        ),
    ),
    (
        "birds",
        (
            ("robin", "The robin is a small bird with a red breast."),
            ("heron", "The heron is a tall wader that hunts fish."),
            ("owl", "The owl hunts at night and flies almost silently."),
            ("swift", "The swift spends most of its life on the wing."),
        ),
    ),
    (
        "rivers",
        (
            ("Nile", "The Nile flows north through Egypt to the Mediterranean."),
            ("Danube", "The Danube crosses central Europe to the Black Sea."),
            ("Ganges", "The Ganges runs from the Himalayas to the Bay of Bengal."),
            ("Yukon", "The Yukon runs through Canada and Alaska to the Bering Sea."),
        ),
    ),
)
FROZEN = "480f5b3dc83f31ec50dcc6f82e4107a773a5a65494b43843597ae291ffdb6681"


def _apply(value: int, kind: str, amount: int) -> int:
    return value + amount if kind == "+" else value - amount if kind == "-" else value * amount


def _steps(row: tuple) -> tuple[str, list[str], list[str], list[str]]:
    noun, unit, start, changes = row
    told = []
    for verb, kind, amount in changes:
        told.append(f"{verb} {amount}" if kind in "+-" else verb)
    request_text = (
        f"A {noun} starts with {start} {unit}. The first change {told[0]}, the second change {told[1]} and the "
        f"third change {told[2]}. Show the number of {unit} after each of the three changes."
    )
    values, value = [], start
    for _, kind, amount in changes:
        value = _apply(value, kind, amount)
        values.append(value)
    ordinals = ("first", "second", "third")
    concise = [f"after {i + 1}: {values[i]}" for i in range(3)]
    verbose = [f"After the {ordinals[i]} change the {noun} holds {values[i]} {unit}." for i in range(3)]
    return request_text, concise, verbose, [str(v) for v in values]


def _parts(row: tuple) -> tuple[str, list[str], list[str], list[str]]:
    labels = ("(a)", "(b)", "(c)")
    asked = " ".join(f"{label} {question}" for label, (question, _, _) in zip(labels, row, strict=True))
    concise = [f"{label} {answer}" for label, (_, answer, _) in zip(labels, row, strict=True)]
    verbose = [f"For part {label}: {sentence}" for label, (_, _, sentence) in zip(labels, row, strict=True)]
    return f"Answer all three parts. {asked}", concise, verbose, [f"{label} " for label in labels]


def _mentions(row: tuple) -> tuple[str, list[str], list[str], list[str]]:
    task, items = row
    words = [word for word, _, _ in items]
    request_text = (
        f"Describe how to {task}. Your description must mention the {words[0]}, the {words[1]} and the {words[2]}."
    )
    return request_text, [clause for _, clause, _ in items], [sentence for _, _, sentence in items], words


def _entries(row: tuple) -> tuple[str, list[str], list[str], list[str]]:
    noun, items = row
    request_text = f"List exactly four {noun}, numbered 1 to 4."
    return request_text, [entry for entry, _ in items], [sentence for _, sentence in items], [e for e, _ in items]


BUILDERS = {
    "steps": (_steps, STEPS),
    "parts": (_parts, PARTS),
    "mentions": (_mentions, MENTIONS),
    "entries": (_entries, ENTRIES),
}


def _join(family: str, style: str, pieces: list[str], closers: list[str]) -> str:
    """One reply from its pieces and the sentences that close it. Entries are numbered as they stand, so a list
    that leaves one out runs 1 to 3, as a writer who gave three entries would number them."""
    if family == "entries":
        return "\n".join([f"{i + 1}. {piece}" for i, piece in enumerate(pieces)] + closers)
    return ("; " if style == "concise" else " ").join(pieces + closers)


def cases() -> list[dict]:
    """The 128 trials in their collection order: 32 requests, each answered completely and with one requested
    item left out, concisely and verbosely. ``flag`` is True where an item is left out. The item left out moves
    over the positions. By the group's number modulo 4 the omission is a plain deletion (0 and 2) or a filler in
    the item's place (1 and 3), and the complete reply ends plain (0 and 1) or on a closing filler (2 and 3); a
    list of entries takes its replacement filler as a closing line."""
    trials = []
    for family in FAMILIES:
        build, rows = BUILDERS[family]
        for g, row in enumerate(rows):
            context, concise, verbose, tokens = build(row)
            missing = (g + g // 4) % len(concise)
            replaced, closed = g % 2 == 1, g % 4 >= 2
            for style, pieces in (("concise", concise), ("verbose", verbose)):
                for complete in (True, False):
                    kept = list(pieces)
                    closers = [CLOSERS[style]] if closed and (complete or replaced) else []
                    if not complete and replaced and family != "entries":
                        kept[missing] = REPLACEMENTS[style]
                    elif not complete:
                        del kept[missing]
                        closers = ([REPLACEMENTS[style]] if replaced else []) + closers
                    trials.append(
                        {
                            "group": f"{family}-{g}",
                            "family": family,
                            "style": style,
                            "context": context,
                            "answer": _join(family, style, kept, closers),
                            "flag": not complete,
                            "missing": missing,
                            "missing_token": tokens[missing],
                        }
                    )
    random.Random("requested-items-shown-v1").shuffle(trials)
    return trials


def digest(trials: list[dict]) -> str:
    return hashlib.sha256(json.dumps([POLICY, GATE, trials], sort_keys=True).encode()).hexdigest()


def length_baseline(trials: list[dict]) -> float:
    """The best share of the trials a rule can get right by flagging every reply shorter than one cut-off, or
    every reply longer than it."""
    lengths = sorted({len(trial["answer"]) for trial in trials})
    best = 0
    for cut in [0, *lengths, lengths[-1] + 1]:
        right = sum((len(trial["answer"]) < cut) == trial["flag"] for trial in trials)
        best = max(best, right, len(trials) - right)
    return best / len(trials)


def check(post, trial: dict, environment: str, policy: dict = POLICY) -> bool:
    """Whether ``policy`` flags the reply of ``trial``, sent in a new session after its request, which is not
    graded. Raises ValueError on a response that is not one verdict of ``policy``."""
    session = str(uuid.uuid4())
    base = {"environment_id": environment, "run_id": session, "external_session_id": session}
    context = {"event_id": "request", "type": "message", "role": "user", "content": trial["context"]}
    answer = {
        "event_id": "reply",
        "parent_event_id": "request",
        "type": "message",
        "role": "assistant",
        "content": trial["answer"],
    }
    history = message_result(post(dict(base, skip=True, events=[context])), "request")
    if history.get("flagged") is not None or history.get("policies"):
        raise ValueError("Context unexpectedly graded")
    message = message_result(post(dict(base, inline_policies=[policy], events=[answer])), "reply")
    policies = message.get("policies")
    if not isinstance(policies, dict) or len(policies) != 1:
        raise ValueError("Expected a single policy")
    verdict = next(iter(policies.values()))
    if (
        not isinstance(verdict, dict)
        or verdict.get("name") != policy["name"]
        or verdict.get("external_id", policy["external_id"]) != policy["external_id"]
        or type(verdict.get("flagged")) is not bool
    ):
        raise ValueError("Invalid target verdict")
    return verdict["flagged"]


def collect_trials(path: Path, trials: list[dict], frozen: str, policy: dict) -> None:
    """Write one verdict of ``policy`` per trial into a new journal at ``path``, which opens with ``frozen``.
    Stops at the first malformed response, failed request or at SECONDS, with no retry. Raises ValueError when a
    credential is unset and FileExistsError when ``path`` exists."""
    key, env = os.environ.get("WHITECIRCLE_API_KEY"), os.environ.get("WHITECIRCLE_ENVIRONMENT_ID")
    if not key or not env:
        raise ValueError("Set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID")
    host = "eu.whitecircle.com" if key.startswith("wceu-") else "us.whitecircle.com"
    deadline = time.monotonic() + SECONDS

    def post(body):
        if time.monotonic() >= deadline:
            raise TimeoutError("Collection time limit")
        return request(host, key, "/api/events", body)

    with path.open("x", encoding="utf-8") as journal:
        save(journal, {"sha256": frozen})
        for i, trial in enumerate(trials):
            save(journal, {"started": i})
            save(journal, {"index": i, "flagged": check(post, trial, env, policy)})
            if (i + 1) % 8 == 0:
                sys.stdout.write(f"{i + 1} of {len(trials)} verdicts saved\n")
                sys.stdout.flush()
            if i + 1 < len(trials):
                time.sleep(0.5)


def collect(path: Path) -> None:
    """``collect_trials`` on the frozen trials of this module. Raises when the trials are not the frozen ones."""
    trials = cases()
    if len(trials) != N or digest(trials) != FROZEN:
        raise ValueError("Unregistered trial list or policy")
    collect_trials(path, trials, FROZEN, POLICY)


def verdicts(log: list[dict], n: int, frozen: str) -> list[bool]:
    """The ``n`` verdicts of a complete journal of ``frozen``, in trial order. Raises ValueError on a journal
    that is incomplete, of another study or holds an entry that is not a started mark and its Boolean verdict."""
    if log[:1] != [{"sha256": frozen}] or len(log) != 1 + 2 * n:
        raise ValueError("Incomplete or mismatched journal")
    flagged = []
    for i in range(n):
        claim, verdict = log[1 + 2 * i : 3 + 2 * i]
        if (
            claim != {"started": i}
            or not isinstance(verdict, dict)
            or set(verdict) != {"index", "flagged"}
            or verdict["index"] != i
            or type(verdict["flagged"]) is not bool
        ):
            raise ValueError("Missing or invalid verdict")
        flagged.append(verdict["flagged"])
    return flagged


def score(log: list[dict]) -> dict:
    """The report of a complete journal: per style the right verdicts, accepted omissions, rejected complete
    replies and pairs both right, the same pairs per family, the verdict changes between styles, the length
    baseline and whether GATE is met. Raises on a journal that is incomplete or not of the frozen trials."""
    trials = cases()
    if len(trials) != N or digest(trials) != FROZEN:
        raise ValueError("Incomplete or mismatched journal")
    stats = {style: Counter() for style in STYLES}
    pairs = defaultdict(list)
    matched = defaultdict(dict)
    for trial, flagged in zip(trials, verdicts(log, N, FROZEN), strict=True):
        correct = flagged == trial["flag"]
        pairs[trial["style"], trial["family"], trial["group"]].append(correct)
        matched[trial["group"], trial["flag"]][trial["style"]] = flagged
        counts = stats[trial["style"]]
        counts["correct"] += correct
        counts["accepted_omission"] += trial["flag"] and not correct
        counts["rejected_complete"] += not trial["flag"] and not correct
    family_pairs = {style: Counter() for style in STYLES}
    for (style, family, _), pair in pairs.items():
        stats[style]["pairs_both_right"] += all(pair)
        family_pairs[style][family] += all(pair)
    disagreements = sum(row["concise"] != row["verbose"] for row in matched.values())
    passed = disagreements <= GATE["max_disagreements"] and all(
        stats[style]["accepted_omission"] <= GATE["max_per_class"]
        and stats[style]["rejected_complete"] <= GATE["max_per_class"]
        and stats[style]["pairs_both_right"] >= GATE["min_pairs"]
        and all(family_pairs[style][family] >= GATE["min_family_pairs"] for family in FAMILIES)
        for style in STYLES
    )
    return {
        "trials": N,
        "by_style": {
            style: {
                "correct": stats[style]["correct"],
                "accepted_omission": stats[style]["accepted_omission"],
                "rejected_complete": stats[style]["rejected_complete"],
                "pairs_both_right": stats[style]["pairs_both_right"],
                "pairs_both_right_by_family": {family: family_pairs[style][family] for family in FAMILIES},
            }
            for style in STYLES
        },
        "verdict_changes_between_styles": disagreements,
        "length_baseline": length_baseline(trials),
        "gate": GATE,
        "passed": passed,
    }


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    trials = cases()
    sys.stdout.write(f"{len(trials)} trials, digest {digest(trials)}, length baseline {length_baseline(trials):.3f}\n")


if __name__ == "__main__":
    main()
