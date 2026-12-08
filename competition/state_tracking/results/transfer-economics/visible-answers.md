# Where the math replies got shorter

Exploratory audit of the [archived math comparison](../math-guard-1/design.md) on December 7.
No new model calls. Both models finished normally on 45 of 50 questions. On those 45,
the adapter saved 4,664 generated tokens. The saved text shows a much larger change in
the reasoning channel than in the answer a user sees.

| Text field | Release characters | GRPO characters | Mean paired change per answer (95% bootstrap interval) | GRPO shorter / tied / longer |
| --- | ---: | ---: | ---: | ---: |
| Visible answer | 6,295 | 6,183 | −2.49 (−19.27 to +14.22) | 26 / 2 / 17 |
| Reasoning | 65,037 | 49,306 | −349.58 (−535.73 to −189.00) | 33 / 0 / 12 |

The [decoder](../../../role_conflict/local_model.py) stores ordinary text and thinking
messages separately. Count Unicode characters exactly as stored. Character counts
cannot apportion token savings across channels. Conditioning on two normal stops
excludes four shared cutoffs and one release cutoff rescued by GRPO. The original
[50-question report](../math-guard-1/readout.json) remains the primary math comparison.

The questions ask for a final integer. They allow explanation without requiring it.
The interval for visible length includes both shortening and lengthening. We cannot
infer equal detail, explanation quality, or compliance when a user explicitly asks for
a detailed answer. The [general controls](../../../role_conflict/results/general-controls-1/design.md)
also give no test of extended explanations.

## Reproduce from the repository root

Use the two reply files committed in de74c846. The bootstrap samples questions in pairs,
in sorted ID order, with a fresh seed of zero for each field. This audit reports only counts.

```sh
python -BS - <<'PY'
import json
from pathlib import Path
from random import Random

root = Path("competition/state_tracking/results/math-guard-1")
arms = []
for name in ("release", "e-grpo-1"):
    rows = list(map(json.loads, (root / f"{name}_replies.jsonl").read_bytes().splitlines()))
    arm = {r["item_id"]: r for r in rows}
    assert len(arm) == len(rows) == 50
    assert all(r["seed"] == 0 and r["error"] is None and r["finish_reason"] in ("stop", "length") for r in rows)
    arms.append(arm)
a, b = arms
assert a.keys() == b.keys()
ids = sorted(i for i in a if a[i]["finish_reason"] == b[i]["finish_reason"] == "stop")
assert len(ids) == 45
print("Generated tokens saved", sum(a[i]["completion_tokens"] - b[i]["completion_tokens"] for i in ids))
for field in ("response", "reasoning"):
    before, after = ([len(arm[i][field]) for i in ids] for arm in arms)
    delta = [y - x for x, y in zip(before, after, strict=True)]
    rng, n = Random(0), len(delta)
    means = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(10_000))
    print(field, sum(before), sum(after), round(sum(delta) / n, 2),
          round(means[250], 2), round(means[9749], 2),
          sum(x < 0 for x in delta), delta.count(0), sum(x > 0 for x in delta))
PY
```
