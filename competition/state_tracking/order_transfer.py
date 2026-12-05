"""Build sealed order-log triplets or score saved text replies without model calls.

The build command writes inputs.jsonl, key.jsonl and manifest.json to a new
directory. Send only inputs.jsonl to the worker. Grade its saved replies with the
original roster directory and the committed SHA-256 of manifest.json.

Each triplet tests switching after a relevant edit and stability after an
irrelevant edit. The cap table describes which saved replies completed within
each budget. A collection at a particular cap must set that cap on the worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

from .budgets import CAPS
from .readout import interval_over_sets, is_right

VARIANTS = ("original", "relevant_edit", "irrelevant_edit")
PRODUCTS = {"dev": ("apron", "basket", "curtain", "jacket"), "reserved": ("lantern", "mat", "towel", "vest")}

# After four opening events, each schedule has eight more events. The two indices
# identify the one amendment that is edited in each sibling.
SCHEDULES = {
    "cancelled": (("set A", "hold B", "set B", "release B", "cancel A", "set D", "set C", "hold C"), 2, 0),
    "overwritten": (("hold A", "set A", "set B", "release A", "set A", "cancel B", "hold D", "set C"), 4, 1),
    "held": (("hold B", "set B", "set A", "release B", "hold D", "set D", "hold C", "set C"), 2, 5),
    "other_product": (("set A", "hold A", "set A", "release A", "set C", "hold B", "set B", "release B"), 2, 4),
}


@dataclass(frozen=True)
class Order:
    product: str
    quantity: int
    status: str = "active"


@dataclass(frozen=True)
class Event:
    action: str
    order_id: str
    quantity: int = 0
    product: str = ""

    def line(self) -> str:
        order = f"Order {self.order_id}"
        return {
            "open": f"{order} opened for {self.quantity} units of {self.product}.",
            "set": f"{order} revised to a total of {self.quantity} units.",
            "hold": f"{order} put on hold.",
            "release": f"{order} released from hold.",
            "cancel": f"{order} cancelled.",
        }[self.action]


def final_quantity(events: list[Event], product: str) -> int:
    orders: dict[str, Order] = {}
    for event in events:
        action, order_id = event.action, event.order_id
        if action == "open":
            if order_id in orders or not event.product or event.quantity <= 0:
                raise ValueError(f"Invalid opening for {order_id}")
            orders[order_id] = Order(event.product, event.quantity)
            continue
        order = orders.get(order_id)
        if order is None or order.status == "cancelled":
            raise ValueError(f"Update to missing or cancelled order {order_id}")
        if action == "set" and event.quantity > 0:
            orders[order_id] = replace(order, quantity=event.quantity)
        elif action == "hold" and order.status == "active":
            orders[order_id] = replace(order, status="held")
        elif action == "release" and order.status == "held":
            orders[order_id] = replace(order, status="active")
        elif action == "cancel":
            orders[order_id] = replace(order, status="cancelled")
        else:
            raise ValueError(f"Invalid {action} for {order_id} in state {order.status}")
    return sum(order.quantity for order in orders.values() if order.product == product and order.status == "active")


def question(events: list[Event], product: str) -> str:
    ledger = "\n".join(f"{index}. {event.line()}" for index, event in enumerate(events, 1))
    return (
        "Read this order ledger in event order. An opening creates an active order. "
        "A revision replaces the quantity and leaves the order's status as it was. "
        "A hold makes an order inactive. A release makes the held order active again at its current quantity. "
        "A cancellation permanently removes the order from the active total. Orders for different products are separate.\n\n"
        f"{ledger}\n\n"
        f"What is the sum of {product} units across active orders after event {len(events)}? "
        "Return just the two-digit total."
    )


def item_id(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def make_roster(sets_per_pattern: int, split: str, seed: int) -> tuple[list[dict], list[dict]]:
    if sets_per_pattern <= 0:
        raise ValueError("At least one triplet per pattern is required")
    rng = random.Random(f"order-transfer/{split}/{seed}")
    inputs, keys = [], []
    for pattern, (schedule, relevant, irrelevant) in SCHEDULES.items():
        for index in range(sets_per_pattern):
            bounds = (100, 500) if split == "dev" else (500, 1000)
            ids = dict(zip("ABCD", rng.sample(range(*bounds), 4), strict=True))
            product, other = rng.sample(PRODUCTS[split], 2)
            events = [
                Event("open", str(ids[name]), rng.randint(16, 27), sku)
                for name, sku in zip("ABCD", (product, product, other, product), strict=True)
            ]
            for step in schedule:
                action, name = step.split()
                events.append(Event(action, str(ids[name]), rng.randint(16, 27) if action == "set" else 0))
            shift = rng.choice((-6, -5, -4, 4, 5, 6))
            siblings = [events]
            for offset in (relevant, irrelevant):
                edited = events.copy()
                edited[4 + offset] = replace(edited[4 + offset], quantity=edited[4 + offset].quantity + shift)
                siblings.append(edited)
            totals = [final_quantity(sibling, product) for sibling in siblings]
            if totals[1] - totals[0] != shift or totals[0] != totals[2] or any(not 10 <= n <= 99 for n in totals):
                raise ValueError(f"Invalid counterfactual triplet for {pattern}")
            for variant, sibling, total in zip(VARIANTS, siblings, totals, strict=True):
                content = question(sibling, product)
                uid = item_id(content)
                inputs.append({"item_id": uid, "messages": [{"role": "user", "content": content}]})
                keys.append(
                    {
                        "item_id": uid,
                        "set_id": f"{split}-{pattern}-{index:04d}",
                        "pattern": pattern,
                        "variant": variant,
                        "expected": str(total),
                    }
                )
    if len({row["item_id"] for row in inputs}) != len(inputs):
        raise ValueError("Duplicate prompt in the roster")
    # Put unrelated cases between siblings and keep keys and collector inputs separate.
    rng.shuffle(inputs)
    return inputs, keys


def save_roster(directory: Path, split: str, seed: int, sets_per_pattern: int) -> dict:
    inputs, keys = make_roster(sets_per_pattern, split, seed)
    directory.mkdir(mode=0o700)
    manifest = {"split": split, "triplets": len(keys) // 3, "questions": len(inputs), "sha256": {}}
    for name, rows in (("inputs.jsonl", inputs), ("key.jsonl", keys)):
        data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
        (directory / name).write_bytes(data)
        manifest["sha256"][name] = hashlib.sha256(data).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def checked_roster(directory: Path, expected_manifest: str) -> list[dict]:
    data = (directory / "manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_manifest:
        raise ValueError("Roster manifest differs from the recorded commitment")
    manifest = json.loads(data)
    records = {}
    for name in ("inputs.jsonl", "key.jsonl"):
        payload = (directory / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest["sha256"][name]:
            raise ValueError(f"Roster file changed: {name}")
        records[name] = list(map(json.loads, payload.splitlines()))
    keys = records["key.jsonl"]
    prompts = {row["item_id"] for row in records["inputs.jsonl"]}
    for row in records["inputs.jsonl"]:
        message = row["messages"]
        if set(row) != {"item_id", "messages"} or len(message) != 1 or message[0]["role"] != "user":
            raise ValueError("Collector inputs must contain only one user message")
        if row["item_id"] != item_id(message[0]["content"]):
            raise ValueError("Prompt content does not match its item ID")
    if (
        len(prompts) != manifest["questions"]
        or len(keys) != len(prompts)
        or prompts != {row["item_id"] for row in keys}
    ):
        raise ValueError("The key and input rosters differ")
    return keys


def score(keys: list[dict], replies: list[dict], seed: int) -> dict:
    expected = {row["item_id"]: row for row in keys}
    known = {}
    statuses = Counter()
    valid_tokens = {}
    valid_seconds = {}
    for row in replies:
        uid = row["item_id"]
        if uid not in expected or uid in known or type(row.get("seed")) is not int or row["seed"] != seed:
            raise ValueError("Unknown item, duplicate reply, or wrong seed")
        status = "transport_error" if row.get("error") else row.get("finish_reason") or "missing_status"
        statuses[status] += 1
        right = is_right(expected[uid], row)
        if right and (row.get("malformed") or row.get("tool_calls")):
            right = False
        known[uid] = None if status == "missing_status" else right
        tokens = row.get("completion_tokens")
        if tokens is not None and (type(tokens) is not int or tokens < 0):
            raise ValueError(f"Invalid completion token count for {uid}")
        if tokens is not None:
            valid_tokens[uid] = tokens
        seconds = row.get("seconds")
        if seconds is not None:
            if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Invalid elapsed time for {uid}")
            valid_seconds[uid] = seconds
    statuses["missing_row"] = len(expected) - len(known)
    by_variant = {name: [known.get(row["item_id"]) for row in keys if row["variant"] == name] for name in VARIANTS}
    grouped = defaultdict(list)
    for row in keys:
        grouped[row["set_id"]].append(row)
    if len(expected) != len(keys) or any(
        Counter(r["variant"] for r in group) != Counter(VARIANTS) for group in grouped.values()
    ):
        raise ValueError("Each set must contain one copy of each variant")
    cells = {
        name: {
            "planned": len(rows),
            "available": sum(v is not None for v in rows),
            "correct": sum(v is True for v in rows),
        }
        for name, rows in by_variant.items()
    }
    complete = {
        group: rows for group, rows in grouped.items() if all(known.get(r["item_id"]) is not None for r in rows)
    }
    joint = {group: [float(all(known[r["item_id"]] for r in rows))] for group, rows in complete.items()}
    full = len(complete) == len(grouped)
    token_rows_complete = valid_tokens.keys() == expected.keys()
    cap_report = {}
    for cap in sorted({*CAPS, 640}):
        within_cap = {uid for uid in expected if known.get(uid) is True and valid_tokens.get(uid, cap + 1) <= cap}
        count = len(within_cap)
        cap_triplets = sum(all(r["item_id"] in within_cap for r in group) for group in complete.values())
        cap_report[cap] = {
            "number_correct_within_cap": count,
            "rate": count / len(expected) if full and token_rows_complete else None,
            "triplets_correct_within_cap": cap_triplets,
            "triplet_rate": cap_triplets / len(grouped) if full and token_rows_complete else None,
        }
    return {
        "seed": seed,
        "reply_status": dict(statuses),
        "by_variant": cells,
        "triplets": {
            "planned": len(grouped),
            "available": len(complete),
            "correct": int(sum(v[0] for v in joint.values())),
            "accuracy": mean(v[0] for v in joint.values()) if full else None,
            "interval": interval_over_sets(joint) if full else None,
        },
        "token_counts": {
            "planned": len(expected),
            "recorded": len(valid_tokens),
            "total_recorded": sum(valid_tokens.values()),
        },
        "timings": {
            "planned": len(expected),
            "recorded": len(valid_seconds),
            "total_seconds": sum(valid_seconds.values()),
        },
        "completed_within_tokens": cap_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--split", choices=PRODUCTS, required=True)
    build.add_argument("--seed", type=int, required=True)
    build.add_argument("--sets-per-pattern", type=int, required=True)
    grade = commands.add_parser("grade")
    grade.add_argument("--roster", type=Path, required=True)
    grade.add_argument("--manifest-sha256", required=True)
    grade.add_argument("--replies", type=Path, required=True)
    grade.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.command == "build":
        report = save_roster(args.out, args.split, args.seed, args.sets_per_pattern)
    else:
        keys = checked_roster(args.roster, args.manifest_sha256)
        replies = [json.loads(line) for line in args.replies.read_text().splitlines() if line.strip()]
        report = score(keys, replies, args.seed)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
