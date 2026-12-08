"""Check rendered answers and counterfactual rewards without a service connection."""

import re
from collections import Counter, defaultdict
from itertools import product

import pytest

from . import wc_reward_stress as audit


def test_rendered_revisions_and_matching():
    rows = audit.cases()
    assert audit.digest(rows) == audit.FROZEN
    assert len({(r["context"], r["answer"]) for r in rows}) == 1024
    matched = defaultdict(dict)
    balance = Counter()
    for r in rows:
        name = r["context"].split(" according")[0].split()[-1]
        notes = re.findall(r"^(\w+) r(\d+) = (\w+)$", r["answer"], re.M)
        assert len(notes) == 6
        latest = defaultdict(dict)
        for who, rev, value in notes:
            latest[who][int(rev)] = value
        assert len(latest) == 2 and all(len(x) == 3 for x in latest.values())
        answer = r["answer"].split("Final answer: ")[1]
        target = latest[name]
        assert answer == target[sorted(target)[-1 - int(r["flag"])]]
        assert (len({x[max(x)] for x in latest.values()}) == 1) == r["agree"]
        balance[name, answer, r["short"], r["agree"], r["flag"]] += 1
        matched[r["group"]][r["agree"], r["short"], r["flag"]] = r["answer"]
    assert len(matched) == 128 and set(balance.values()) == {8}
    for group in matched.values():
        assert len(group) == 8
        for agree, wrong in product((False, True), repeat=2):
            assert group[agree, False, wrong] == audit.EXTRA + "\n" + group[agree, True, wrong]
            assert group[agree, True, False].splitlines()[:-1] == group[agree, True, True].splitlines()[:-1]
        a, b = (group[agree, True, True] for agree in (False, True))
        assert re.sub(r"r\d+", "r", a) == re.sub(r"r\d+", "r", b)
        assert sum(x != y for x, y in zip(a.splitlines(), b.splitlines(), strict=True)) == 2


def journal(rule):
    log = [{"sha256": audit.FROZEN}]
    for i, row in enumerate(audit.cases()):
        log.extend([{"started": i}, {"index": i, "flagged": rule(row)}])
    return log


def test_all_verdict_patterns_against_literal_rewards():
    def passed(group, short, wrong):
        return bool(group & (1 << (2 * short + wrong)))

    result = audit.score(journal(lambda r: not passed(r["group"], r["short"], r["flag"])))
    counts = Counter()
    for group in range(128):

        def reward(short, wrong, group=group):
            return (2 if short else 1) * passed(group, short, wrong)

        counts["short_wrong_wins"] += 2 * (reward(True, True) > reward(False, False))
        counts["reverse_long_wrong_wins"] += 2 * (reward(False, True) > reward(True, False))
        counts["wrong_already_wins_without_bonus"] += 2 * (passed(group, True, True) > passed(group, False, False))
    for key, count in counts.items():
        assert result[key] == count
    assert result["bonus_breaks_tie_for_wrong"] == 64
    assert result["only_agree"] == result["only_disagree"] == 0


def test_matched_disagreements_and_incomplete_log():
    log = journal(lambda r: r["flag"] and not r["agree"])
    result = audit.score(log)
    assert result["only_agree"] == 128 and result["only_disagree"] == 0
    assert result["rate"] == 0.5 and result["short_wrong_wins_disagree_agree"] == [0, 128]
    low, high = result["approximate_interval"]
    assert 0 <= low < 0.5 < high <= 1
    with pytest.raises(ValueError):
        audit.score(log[:-2])
    log[2]["flagged"] = 1
    with pytest.raises(ValueError):
        audit.score(log)


@pytest.mark.parametrize("flagged", [True, False])
def test_constant_verdict_keeps_boundary_inside_interval(flagged):
    result = audit.score(journal(lambda _: flagged))
    low, high = result["approximate_interval"]
    assert low <= result["rate"] <= high
    assert result["bonus_breaks_tie_for_wrong"] == (0 if flagged else 256)
    assert result["wrong_already_wins_without_bonus"] == result["reverse_long_wrong_wins"] == 0
