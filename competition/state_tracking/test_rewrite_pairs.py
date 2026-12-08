"""Check the A::B projection and reconstruct pair membership from its prompts alone."""

import hashlib
import json
from collections import Counter, defaultdict

from .rewrite_pairs import PROMPT, RESULTS, copy_flags, linear, orbit, parallel, prior_programs, projection


def test_projection_is_blind_and_reproducible():
    raw, commitment = projection()
    assert raw == (RESULTS / "loop-rewrite-1" / "inputs.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "5724888aa6ab09aefa10c50655f06962c85cd60facbe5e01103061752534880f"
    assert commitment == "6dbb646a386749e305458c40b45afd865b1a8aa5cee5fd01a7a3e424b99eee88"
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == len({r["item_id"] for r in rows}) == 48
    groups = defaultdict(list)
    banned = prior_programs()
    seen = set()
    for row in rows:
        assert set(row) == {"item_id", "messages"}
        (message,) = row["messages"]
        assert set(message) == {"role", "content"} and message["role"] == "user"
        assert message["content"].startswith(PROMPT)
        x = tuple(message["content"].removeprefix(PROMPT).split())
        assert len(x) == 10 and x not in banned and not seen.intersection(orbit(x))
        seen.update(orbit(x))
        answer, waves = parallel(x)
        other, inv, peak = linear(x)
        assert answer == other
        it = iter(x)
        assert not all(t in it for t in answer)
        key = tuple(sorted(x)), len(answer), sum(map(sum, waves)), waves[0], inv, peak, copy_flags(x, answer)
        groups[key].append((len(waves), answer))
    assert len(groups) == 24
    counts = Counter()
    for values in groups.values():
        (i, a), (j, b) = sorted(values)
        assert (i, j) == (3, 5) and a != b
        counts[len(a), sorted(a) == sorted(b)] += 1
    assert counts == {(6, True): 7, (8, True): 7, (6, False): 5, (8, False): 5}
