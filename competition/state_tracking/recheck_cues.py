"""Count explicit checking language in archived development replies. No judgment of intent or new grading."""

import json
import re
import sys
from collections import Counter

from .named_updates import archives
from .paired_readout import SEEDS
from .rank_text import layout

EXAMPLES = frozenset({"dev-bins-0003::depth-4", "dev-bins-0001::depth-2"})
NARROW = r"\b(?:wait|(?:re|double)[ ‐‑-]?check|check\s+again|let\s+me\s+check|verify|hold\s+on)\b"
EXPLICIT = re.compile(NARROW, re.I)
BROAD = re.compile(NARROW + r"|\?|\b(?:check|checking|actually|oops|correction|recalculate)\b", re.I)


def compare(items, first, second, seeds, pattern):
    """Count both replies for each key. A shared line requires one ordered pass in each reply."""
    groups = {}
    counts = Counter()
    terms = (Counter(), Counter())
    for item in items:
        group = groups.setdefault(item["set_id"], [0, 0])
        for seed in seeds:
            key = item["item_id"], seed
            rows = first[key], second[key]
            texts = [r["reasoning"] or "" for r in rows]
            matches = [pattern.findall(t) for t in texts]
            cues = [len(m) for m in matches]
            for tally, words in zip(terms, matches, strict=True):
                tally.update(" ".join(w.lower().split()) for w in words)
            lengths = [r["completion_tokens"] for r in rows]
            delta = lengths[0] - lengths[1]
            stopped = all(r["finish_reason"] == "stop" for r in rows)
            counts["pairs"] += 1
            counts["saved"] += delta
            counts["both_stopped"] += stopped
            counts["shared_cue"] += all(cues)
            if not any(cues):
                counts["neither"] += 1
                counts["saved_neither"] += delta
            lines = [layout(t) for t in texts]
            aligned = all(lines)
            if aligned:
                counts["aligned_replies"] += 1
                marked = [
                    {j for j, (_, p, q) in enumerate(spans) if pattern.search(t[p:q])}
                    for t, spans in zip(texts, lines, strict=True)
                ]
                counts["shared_marked_lines"] += len(marked[0] & marked[1])
            for j, prefix in enumerate(("first_", "second_")):
                hit = bool(cues[j])
                group[j] += hit
                counts[prefix + "flagged"] += hit
                counts[prefix + "flagged_if_both_stopped"] += hit and stopped
                counts[prefix + "mentions"] += cues[j]
                counts[prefix + "tokens"] += lengths[j]
                if aligned:
                    counts[prefix + "marked_lines"] += len(marked[j])
    return {"totals": dict(counts), "by_set": groups, "terms": terms}


def both_rules(items, first, second, seeds):
    return {k: compare(items, first, second, seeds, p) for k, p in (("explicit", EXPLICIT), ("broad", BROAD))}


def lotus_example(arm):
    """Report literal mentions in a selected example. Earlier counts can describe a previous state."""
    records = []
    for seed in SEEDS:
        row = arm["dev-bins-0001::depth-2", seed]
        text = row["reasoning"]
        _, start, end = layout(text)[8]
        line = text[start:end]
        values = list(re.finditer(r"\blotus\s*=?\s*([0-9]+)\b", line, re.I))
        cue = EXPLICIT.search(line)
        records.append(
            {
                "seed": seed,
                "first_labeled_count": int(values[0][1]),
                "last_labeled_count": int(values[-1][1]),
                "cue_between": bool(cue and values[0].end() <= cue.start() < values[-1].start()),
                "reported": int(row["response"].strip()),
            }
        )
    return records


def analyze():
    dev, paired, rank, fresh, arms = archives()
    rest = [i for i in dev if i["item_id"] not in EXAMPLES]
    if len(rest) != 58:
        raise ValueError("Expected both motivating examples on the development roster")
    return {
        "lotus_step_9": lotus_example(paired["adapter"]),
        "release_vs_grpo": both_rules(dev, paired["release"], paired["adapter"], SEEDS),
        "without_examples": both_rules(rest, paired["release"], paired["adapter"], SEEDS),
        "permuted_vs_short": both_rules(dev, rank["permuted"], rank["ordinary"], [0]),
        "fresh_release_vs_seed": {
            n: both_rules(fresh, arms["release"], arms[n], [0]) for n in ("seed0", "seed2", "seed3")
        },
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(analyze(), sort_keys=True, indent=2) + "\n")
