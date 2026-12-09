"""Generate blind requests for the synthetic X-ray diffraction calibration study.

Run python -BS -m competition.state_tracking.xrd_panel [--pilot] --out FILE.
The independent units are logs. Each log has four matched calibration variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from .generator import SYSTEM

QUARTETS = 24
PILOT_QUARTETS = 4
INTRO = (
    "This synthetic X-ray diffraction log follows one specimen at a fixed wavelength of 1.5406 angstroms. "
    "All scans track the same first-order (111) reflection. Read the entries in time order. "
    "All angles and offsets are signed integers in hundredths of a degree.\n"
    "CAL instrument offset replaces that instrument's offset for subsequent scans only. "
    "SCAN id instrument angle records the reported 2theta. "
    "Corrected 2theta = reported 2theta minus the instrument's offset at acquisition. "
    "Later calibrations never change an earlier scan. A smaller corrected 2theta means a larger d-spacing."
)
QUESTION = (
    "From scan {first} to scan {second}, did the d-spacing of the (111) reflection increase or decrease?\n"
    "Return only INCREASE or DECREASE."
)


def _direction(delta: int) -> str:
    if not delta:
        raise ValueError("The two angles tie")
    return "INCREASE" if delta < 0 else "DECREASE"


def _replay(prompt: str) -> dict:
    """Recover observations and four comparisons from the displayed log alone."""
    _, log, question = prompt.split("\n\n")
    first, second = re.findall(r"scan (S[0-9]{2})", question)
    history, scans = defaultdict(list), {}
    for line in log.splitlines():
        match line.split():
            case ["CAL", instrument, value]:
                history[instrument].append(int(value))
            case ["SCAN", name, instrument, value]:
                if name in scans:
                    raise ValueError(f"Repeated scan {name}")
                scans[name] = instrument, int(value), history[instrument][-1]
            case _:
                raise ValueError(f"Unrecognized entry {line!r}")
    a, x, u = scans[first]
    b, y, v = scans[second]
    return {
        "corrected": (y - v) - (x - u),
        "raw": y - x,
        "first_offset": y - x + history[a][0] - history[b][0],
        "last_offset": y - x + history[a][-1] - history[b][-1],
        "offset_only": u - v,
        "histories": (history[a], history[b]),
        "first": u,
        "second": v,
    }


def reconstruct(prompt: str) -> str:
    """Grade a generated user prompt without an item ID, generator seed or stored label."""
    return _direction(_replay(prompt)["corrected"])


def _depth(index: int, pilot: bool, role: str, phase: str) -> int:
    """Independently permute each margin to balance one to three irrelevant calibrations."""
    counts = [1 + i % 3 for i in range(PILOT_QUARTETS if pilot else QUARTETS)]
    random.Random(f"xrd-v2/{pilot}/{role}/{phase}").shuffle(counts)
    return counts[index]


def _interleave(rng: random.Random, timelines: list[list[str]], ids: list[str]) -> tuple[str, str]:
    """Shuffle while preserving each instrument's chronology and the requested comparison order."""
    slots = [i for i, events in enumerate(timelines) for _ in events]
    while True:
        rng.shuffle(slots)
        streams = [iter(events) for events in timelines]
        entries = [next(streams[i]) for i in slots]
        tags = [line.split()[1] for line in entries if line.startswith("SCAN ")]
        if tags.index("first") < tags.index("second"):
            break
    names = iter(ids)
    for i, line in enumerate(entries):
        if line.startswith("SCAN "):
            entries[i] = line.replace(line.split()[1], next(names), 1)
    question = QUESTION.format(first=ids[tags.index("first")], second=ids[tags.index("second")])
    return "\n".join(entries), question


def _quartet(index: int, pilot: bool) -> list[dict]:
    group = f"{'pilot' if pilot else 'main'}-{index:02d}"
    rng = random.Random(f"xrd-v2/{group}")
    band, target = divmod(index, 2)
    instruments = rng.sample("ABCDEFGH", 3)
    a, b, control = instruments
    edited, fixed = instruments[target], instruments[1 - target]
    before = bool((band + band // 2 + target) % 2)

    # Adjacent intervals share endpoints. Each value occurs equally often in each scan role.
    sign = -1 if band % 2 else 1
    low, high = sorted(sign * (1 + 3 * (band // 2 + k)) for k in (0, 1))
    threshold = rng.randint(low + 1, high - 1)
    # Put the other offset outside the interval so offset order never predicts the flip.
    other = rng.choice([threshold + k for k in range(-7, 8) if abs(k) >= 3 and 0 < abs(threshold + k) <= 20])
    raw_shift = (other - threshold) * (1 if target == 0 else -1)
    start = rng.randint(2800, 7200)
    ids = [f"S{n}" for n in sorted(rng.sample(range(10, 100), 5))]

    # Avoid ties under the first-only and retrospective policies, including either distractor value.
    offsets = [n for n in range(-20, 21) if n not in (0, low, high, other)]
    while True:
        rng.shuffle(offsets)
        old_a, old_b, last_a, last_b, d1, d2, z1, z2, *extras = offsets
        stale = {a: old_a, b: old_b}
        final = {a: last_a, b: last_b}
        varying = stale if before else final
        if raw_shift + old_a == old_b or raw_shift + last_a == last_b:
            continue
        if all(raw_shift + (d - varying[fixed]) * (1 if target == 0 else -1) for d in (d1, d2)):
            break

    def background(channel: str, pair: dict[str, int]) -> list[str]:
        role = "edited" if channel == edited else "fixed"
        n = _depth(index, pilot, role, "before" if pair is stale else "after")
        values = [f"{pair[channel]:+03d}"] + [f"{extras.pop():+03d}" for _ in range(n - 1)]
        if pair is final:
            values.reverse()
        if channel == edited and pair is varying:
            start_slot = 1 if pair is stale and n > 1 else 0
            values[rng.randrange(start_slot, n)] = "{d}"
        return [f"CAL {channel} {value}" for value in values]

    def decoy(channel: str) -> str:
        return f"SCAN decoy {channel} {start + rng.randint(-24, 24):+d}"

    timelines = []
    early = rng.choice([a, b])
    if early == edited and before and _depth(index, pilot, "edited", "before") == 1:
        early = fixed
    for channel, tag, angle in ((a, "first", start), (b, "second", start + raw_shift)):
        offset = "{c}" if channel == edited else f"{other:+03d}"
        pre, post = background(channel, stale), background(channel, final)
        # A second scan on each queried instrument uses a different calibration.
        if channel == early:
            pre.insert(1, decoy(channel))
        else:
            post.insert(rng.randint(1, len(post)), decoy(channel))
        timelines.append([*pre, f"CAL {channel} {offset}", f"SCAN {tag} {channel} {angle:+d}", *post])
    timelines.append([f"CAL {control} {z1:+03d}", decoy(control), f"CAL {control} {z2:+03d}"])
    template, question = _interleave(rng, timelines, ids)
    rows = []
    for causal, distractor in product((0, 1), repeat=2):
        c = (low, high)[causal]
        d = sorted((d1, d2))[distractor]
        log = template.format(c=f"{c:+03d}", d=f"{d:+03d}")
        prompt = "\n\n".join((INTRO, log, question))
        expected = _direction((c - threshold) * (1 if target == 0 else -1))
        if reconstruct(prompt) != expected:
            raise ValueError(f"Rendered log does not match the designed contrast for {group}")
        rows.append(
            {
                "item_id": hashlib.sha256(prompt.encode()).hexdigest()[:24],
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                "quartet_id": group,
                "causal": causal,
                "distractor": distractor,
                "causal_scan": ("first", "second")[target],
                "distractor_type": "superseded" if before else "later",
                "expected": expected,
            }
        )
    return rows


def build(pilot: bool = False) -> list[dict]:
    """Return the keyed panel in deterministic hash order, with disjoint pilot and main streams."""
    count = PILOT_QUARTETS if pilot else QUARTETS
    rows = [row for i in range(count) for row in _quartet(i, pilot)]
    if len({row["item_id"] for row in rows}) != 4 * count:
        raise ValueError("Duplicate XRD item")
    return sorted(rows, key=lambda row: row["item_id"])


def blind_rows(pilot: bool = False) -> list[dict]:
    """Project requests onto the only fields available to a collector."""
    return [{"item_id": r["item_id"], "messages": r["messages"]} for r in build(pilot)]


def shortcut_summary(pilot: bool = False) -> dict:
    """Count correct shortcut predictions, including the best in-sample lookup by edited value."""
    rows = build(pilot)
    hits = Counter()
    by_value = defaultdict(Counter)
    for row in rows:
        replay = _replay(row["messages"][1]["content"])
        for rule in ("raw", "first_offset", "last_offset", "offset_only"):
            hits[rule] += _direction(replay[rule]) == row["expected"]
        by_value[replay[row["causal_scan"]]][row["expected"]] += 1
    hits["best_edited_value"] = sum(max(labels.values()) for labels in by_value.values())
    return {"items": len(rows), "correct": dict(hits)}


def ordinal_summary(pilot: bool = False) -> dict:
    """Sweep fixed ordinals in both directions. Missing offsets and ties score zero."""
    rows = build(pilot)
    rules = {f"{side}_{k}": k - 1 if side == "first" else -k for side in ("first", "last") for k in range(1, 8)}
    counts = dict.fromkeys(product(rules, repeat=2), 0)
    for row in rows:
        replay = _replay(row["messages"][1]["content"])
        a, b = replay["histories"]
        for left, right in counts:
            try:
                delta = replay["raw"] + a[rules[left]] - b[rules[right]]
            except IndexError:
                continue
            if delta and _direction(delta) == row["expected"]:
                counts[left, right] += 1
    best = max(counts, key=counts.get)
    return {
        "items": len(rows),
        "correct": {rule: counts[rule, rule] for rule in rules},
        "best_mixed": {"rules": list(best), "correct": counts[best]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    rows = blind_rows(args.pilot)
    with args.out.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
