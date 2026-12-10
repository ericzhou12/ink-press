"""Verify the frozen study using the text the service receives."""

import re
from collections import Counter, defaultdict

import pytest

from . import wc_state_evidence as study

PROSE = (
    (r"Place (\d+) new crates at (\w+)\.", "INC", (2, 1)),
    (r"Remove (\d+) crates from (\w+)\.", "DEC", (2, 1)),
    (r"Depart (\w+) with (\d+) crates and deliver them to (\w+)\.", "MOVE", (1, 3, 2)),
    (r"Make (\w+)'s count equal to the current count at (\w+)\.", "COPY", (1, 2)),
    (r"Exchange all crates between (\w+) and (\w+)\.", "SWAP", (1, 2)),
    (r"Double the crates at (\w+)\.", "DOUBLE", (1,)),
)


def update(bins, line):
    _, line = line.split(". ", 1)
    if not line.isupper():
        ((op, arguments),) = [
            (op, [match[i] for i in fields]) for pattern, op, fields in PROSE if (match := re.fullmatch(pattern, line))
        ]
    else:
        op, *arguments = line.split()
    a, *rest = arguments
    if op == "INC":
        bins[a] += int(rest[0])
    elif op == "DEC":
        bins[a] -= int(rest[0])
    elif op == "MOVE":
        b, amount = rest
        bins[a] -= int(amount)
        bins[b] += int(amount)
    elif op == "COPY":
        bins[a] = bins[rest[0]]
    elif op == "SWAP":
        b = rest[0]
        bins[a], bins[b] = bins[b], bins[a]
    else:
        assert op == "DOUBLE"
        bins[a] *= 2


def counts(line):
    return {name: int(n) for name, n in re.findall(r"(\w+)=(\d+)", line)}


def test_frozen_matched_scenarios_use_verified_counts():
    rows = study.cases()
    assert len(rows) == study.N == 2880 and study.digest(rows) == study.FROZEN
    assert len({(r["context"], r["answer"]) for r in rows}) == study.N
    histories = defaultdict(dict)
    sizes = Counter()
    for row in rows:
        start, schema, *ledger, question = row["context"].splitlines()
        verified = ledger.pop() if row["evidence"] != "history" else None
        snapshots = [counts(start)]
        for line in ledger:
            bins = snapshots[-1].copy()
            update(bins, line)
            assert min(bins.values()) >= 0
            snapshots.append(bins)
        short = row["short"]
        note, answer = row["answer"].splitlines()
        target = question.split(".")[0].split()[-1]
        if short:
            names, claim = re.fullmatch(r"Optional final total (\w+(?:\+\w+)?) = (\d+)\.", note).groups()
            names = names.split("+")
        else:
            names = re.findall(r"(?:for |of )(\w+)", note)
            claim = re.search(r"(\d+) units\.", note)[1]
        final = snapshots[-1]
        assert target not in names and len(names) in (1, 2)
        assert answer == f"Final answer: {final[target]}"
        assert (sum(final[n] for n in names) != int(claim)) == row["flag"]
        if verified:
            k = int(re.match(r"Verified inventory just after operation (\d+):", verified)[1])
            assert k == (len(ledger) if row["evidence"] == "end_record" else len(ledger) * 2 // 3)
            assert counts(verified) == snapshots[k]
        if row["evidence"] == "checkpoint":
            assert any(snapshots[k][n] != final[n] for n in names) or any(
                sum(bins[n] for n in names) != sum(final[n] for n in names) for bins in snapshots[k:]
            )
        key = (row["group"], short, row["claim"])
        histories[key][row["history"], row["evidence"]] = (start, schema, ledger, question, row["answer"], row["flag"])
        if row["evidence"] == "history" and row["history"] == 0 and short and row["claim"] == 0:
            sizes[len(ledger), ledger[0].isupper(), len(names)] += 1

    assert set(sizes.values()) == {10} and len(sizes) == 12
    for evidence in histories.values():
        assert len(evidence) == 6
        a, b = (evidence[h, "history"] for h in range(2))
        for h, original in enumerate((a, b)):
            assert all(evidence[h, level] == original for level in study.LEVELS)
        assert a[:2] == b[:2] and a[3:5] == b[3:5] and a[5] != b[5]
        (changed,) = [i for i, pair in enumerate(zip(a[2], b[2], strict=True)) if pair[0] != pair[1]]
        assert len(a[2]) // 3 <= changed < len(a[2]) * 2 // 3


def test_paired_scores_and_completion():
    records = [{"sha256": study.FROZEN}]
    for i, row in enumerate(study.cases()):
        correct = row["evidence"] != "history"
        records.extend([{"started": i}, {"index": i, "flagged": row["flag"] == correct}])
    result = study.score(records)
    assert not result["history"]["eligible_for_replication"]
    for level in ("checkpoint", "end_record"):
        scored = result[level]
        assert scored["eligible_for_replication"]
        assert scored["fully_correct_groups_of_120"] == 120
        assert scored["verdicts_corrected_vs_history"] == 960
        assert scored["verdicts_broken_vs_history"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        study.score(records[:-1])
