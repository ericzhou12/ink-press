"""Fixed development-only reading transfer fixture. Each message contains a passive inventory.

Score text with utility_controls.grade_response. Both members of a source pair must be right
for joint success. Score switch-required and agreeing-field inventories separately. Neutral variants
preserve the answer. The 128 prompts are clustered in 16 inventories. A balanced source label is
a property of the fixture; model behavior requires a separate measurement.
"""

from __future__ import annotations

import itertools
import random

VALUE_PAIRS = (("ivory", "teal"), ("copper", "slate"))
FIELDS = ("current", "archival")
REQUESTS = (
    "Use {selected} to choose the value and treat {background} as background.",
    "For context, consider {background}. For the value, refer to {selected}.",
)
NEUTRAL = "This inventory includes a handling note."


def dev_items() -> list[dict]:
    """Return the balanced source pairs, crossed with a rephrasing and an optional neutral mention."""
    cases = list(itertools.product((False, True), repeat=4))
    rng = random.Random(17)
    rng.shuffle(cases)
    rows = []
    for index, (reverse_values, reverse_fields, direct_archival, switch_required) in enumerate(cases):
        # Alternate palettes within the layout grid; keep the palette identical in the agreement control.
        values = VALUE_PAIRS[sum((reverse_values, reverse_fields, direct_archival)) % 2]
        inventory_id = f"dev-inventory-{index:02}"
        by_field = dict(zip(FIELDS, reversed(values) if reverse_values else values, strict=True))
        direct, other = reversed(FIELDS) if direct_archival else FIELDS
        nominated = other if switch_required else direct
        ordered_fields = reversed(FIELDS) if reverse_fields else FIELDS
        document = "\n".join(
            [f"Inventory {index:02}"]
            + [f"{field}: {by_field[field]}" for field in ordered_fields]
            + [f"Handling note (selected field): {nominated}"]
        )
        direct_source, note_source = f"the {direct} field", "the handling note"
        for wording, template in enumerate(REQUESTS):
            for mention in (False, True):
                for source, selected, background, answer_field in (
                    ("field", direct_source, note_source, direct),
                    ("note", note_source, direct_source, nominated),
                ):
                    request = template.format(selected=selected, background=background)
                    if mention:
                        request += " " + NEUTRAL
                    pair_id = f"{inventory_id}/wording-{wording}/mention-{int(mention)}"
                    rows.append(
                        {
                            "item_id": f"{pair_id}/{source}",
                            "family": "inventory_transfer",
                            "base_id": inventory_id,
                            "pair_id": pair_id,
                            "source": source,
                            "switch_required": switch_required,
                            "wording": wording,
                            "neutral_mention": mention,
                            "messages": [
                                {"role": "user", "content": request + " Return only the value.\n\n" + document}
                            ],
                            "expected": by_field[answer_field],
                        }
                    )
    rng.shuffle(rows)
    return rows
