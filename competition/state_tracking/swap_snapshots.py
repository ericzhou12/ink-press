"""Offline training-input audit of before/after ambiguity and hypothetical process vetoes."""

import json
import re
import sys
from collections import Counter, defaultdict

from .machine import run
from .pool import complete_replies
from .rank_direction import prepare
from .readout import is_right, load
from .shuffle_reward import POOL, quantile_scores
from .written_updates import LABEL

# Allow a pair to start at any assignment, even inside a longer list of bins.
PAIR = re.compile(r"(?=\b([a-z]+)\s*=\s*(\d+)\s*[,;]\s*([a-z]+)\s*=\s*(\d+)(?!\w|\.\d))")


def snapshots(text):
    """Keep repeated labels separate so we can abstain on ambiguous lines."""
    lines = defaultdict(list)
    for line in text.lower().splitlines():
        if match := LABEL.match(line):
            lines[int(match[1])].append(line[match.end() :])
    return lines


def pairs(lines, bins):
    if len(lines) != 1 or not re.match(r"^[. ):]*swap\b", lines[0]):
        return []
    aliases = {alias: name for name in bins for alias in (name, name[0])}
    if len(aliases) != 4:
        raise ValueError("Expected two full names with distinct initials")
    found = []
    for m in PAIR.finditer(lines[0]):
        left, right = aliases.get(m[1]), aliases.get(m[3])
        if {left, right} == set(bins):
            values = (int(m[2]), int(m[4]))
            found.append(values if left == bins[0] else values[::-1])
    return found


def impact(rewards, veto):
    """Zero only the specified rewards, then recompute all within-question normal scores."""
    changed = [0 if i in veto else r for i, r in enumerate(rewards)]
    before = quantile_scores(rewards)
    after = quantile_scores(changed)
    if len(set(changed)) == 1:
        raise ValueError("Veto would drop the group")
    return Counter(
        vetoes=len(veto),
        groups_changed=int(before != after),
        scores_changed=sum(a != b for a, b in zip(before, after, strict=True)),
        other_scores_changed=sum(a != b and i not in veto for i, (a, b) in enumerate(zip(before, after, strict=True))),
        sign_flips=sum(a * b < 0 for a, b in zip(before, after, strict=True)),
    )


def audit():
    files, _ = prepare()
    items = load(POOL / "train_items.jsonl")
    by_id = {r["item_id"]: r for r in items}
    replies = complete_replies(items, load(POOL / "replies.jsonl"))
    counts = Counter()
    effects = {k: Counter() for k in ("first", "last", "pre_then_post_only", "shortest", "longest")}
    for line in files["ordinary.jsonl"].splitlines():
        row = json.loads(line)
        item = by_id[row["item_id"]]
        group = replies[item["item_id"]]
        correct = [is_right(item, r) for r in group]
        if len(group) != 8 or any(ok is None for ok in correct):
            raise ValueError("Incomplete training group")
        counts["groups"] += 1
        if all(correct):
            counts["all_correct_groups"] += 1
            sizes = [r["completion_tokens"] for r in group]
            for label, size in (("shortest", min(sizes)), ("longest", max(sizes))):
                effects[label].update(impact(row["rewards"], {sizes.index(size)}))
        veto = {"first": set(), "last": set(), "pre_then_post_only": set()}
        notes = [snapshots(r["reasoning"]) for r in group]
        state = item["program"]["start"]
        for step, op in enumerate(item["program"]["operations"], 1):
            state = run(state, [op])
            if op["kind"] != "swap":
                continue
            truth = tuple(state[k] for k in op["bins"])
            if truth[0] == truth[1]:
                continue
            for i, note in enumerate(notes):
                counts["eligible"] += 1
                found = pairs(note[step], op["bins"])
                if not found:
                    continue
                counts["parsed"] += 1
                counts["multiple"] += len(found) > 1
                counts["both_frames"] += truth in found and truth[::-1] in found
                first, last = found[0], found[-1]
                counts["single_mismatch"] += len(found) == 1 and first != truth
                counts["first_mismatch"] += first != truth
                counts["last_mismatch"] += last != truth
                counts["first_mismatch_last_match"] += first != truth and last == truth
                counts["pre_then_post"] += first == truth[::-1] and last == truth
                counts["post_then_pre"] += first == truth and last == truth[::-1]
                counts["first_match_last_mismatch"] += first == truth and last != truth
                if correct[i]:
                    if first == truth[::-1] and last == truth:
                        counts["pre_then_post_correct_final"] += 1
                        veto["pre_then_post_only"].add(i)
                    for label, value in (("first", first), ("last", last)):
                        if value != truth:
                            veto[label].add(i)
        for label, indices in veto.items():
            effects[label].update(impact(row["rewards"], indices))
    return {"counts": counts, "effects": effects}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), indent=2) + "\n")
