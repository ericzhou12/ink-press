"""How often did every assignment of a development problem finish correctly within a budget?"""

import json
import re
import sys
from collections import Counter, defaultdict
from hashlib import sha256

from .budget_frontier import LIMIT, archive
from .budgets import CAPS
from .generator import generate
from .paired_readout import SEEDS, index_rows
from .rank_direction import ARMS
from .rank_readout import audit
from .rank_text import REVISION, ROOT
from .readout import is_right, load
from .request_time import layouts

RANK_HASH = "d360d82e85f1fac1c349308e68255f54c22208876867029e8befadb1bec8ad5e"


def group_inputs(items, arms):
    """Compare the text the model saw, without relying on the order of serialized start keys."""
    if items != generate("dev", 10, 0):
        raise ValueError("Expected the original development questions in generator order")
    groups = defaultdict(list)
    masked_by_set = {}
    features = {key: defaultdict(Counter) for key in ("masked", "plus_length", "plus_frequencies")}
    for item in items:
        groups[item["set_id"]].append(item)
        opening, *steps, blank, question = item["messages"][-1]["content"].splitlines()
        names = sorted(item["program"]["start"])
        pattern = re.compile(r"\b(?:" + "|".join(names) + r")(?= bin\b)")
        text = "\n".join(steps)
        counts = Counter(pattern.findall(text))
        if counts != Counter(b for op in item["program"]["operations"] for b in op["bins"]):
            raise ValueError("Unmatched bin name")
        masked = (opening, pattern.sub("_", text), blank, question)
        if masked_by_set.setdefault(item["set_id"], masked) != masked:
            raise ValueError("More than the assignment changed inside a set")
        sizes = {arm[item["item_id"], seed]["prompt_tokens"] for arm in arms for seed in SEEDS}
        if len(sizes) != 1:
            raise ValueError("Prompt lengths disagree")
        lengths = (*masked, sizes.pop())
        frequencies = (*lengths, tuple(counts[n] for n in names))
        for key, values in (("masked", masked), ("plus_length", lengths), ("plus_frequencies", frequencies)):
            features[key][values][item["expected"]] += 1
    if len(features["masked"]) != len(groups):
        raise ValueError("The masked prompts no longer match the sets")
    # Give each input class the most frequent correct label, even though it is unknown at inference.
    bounds = {
        name: {"classes": len(rows), "best_lookup": sum(max(v.values()) for v in rows.values())}
        for name, rows in features.items()
    }
    return groups, bounds


def complete_sets(groups, rows, seeds):
    """An error disqualifies the whole set. A missing observation invalidates the comparison."""
    maxima = {}
    for name, group in groups.items():
        pairs = [(item, rows[item["item_id"], seed]) for item in group for seed in seeds]
        grades = [is_right(item, row) for item, row in pairs]
        if None in grades:
            raise ValueError("Request failed")
        maxima[name] = max(row["completion_tokens"] for _, row in pairs) if all(grades) else None
    return {
        "maxima": maxima,
        "complete": {cap: sum(n is not None and n <= cap for n in maxima.values()) for cap in CAPS},
        "mean_min_credit": sum(LIMIT - n for n in maxima.values() if n is not None) / (len(groups) * LIMIT),
    }


def analyze():
    items, jobs = layouts()
    paired = jobs["single_job"]
    groups, bounds = group_inputs(items, paired)
    by_id, models = archive()
    if list(by_id.values()) != items or (sha256((ROOT / "sha256.json").read_bytes()).hexdigest() != RANK_HASH):
        raise ValueError("Unexpected development archive")
    audit(ROOT, REVISION)
    ranks = {arm: index_rows(items, load(ROOT / f"rank-direction-1-{arm}/replies.jsonl"), seeds=(0,)) for arm in ARMS}
    return {
        "input_bounds": bounds,
        "three_draws": {
            name: complete_sets(groups, rows, SEEDS)
            for name, rows in zip(("release", "e-grpo-1"), paired, strict=True)
        },
        "one_draw": {name: complete_sets(groups, rows, (0,)) for name, rows in (models | ranks).items()},
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), indent=2) + "\n")
