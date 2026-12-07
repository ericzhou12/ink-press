# The reader missed three swaps despite recovering both numbers

On December 7, Qwen3-30B-A3B-Instruct-2507 on Nebius completed all 56 synthetic notes.
It passed 20 of 24 label-swap pairs and 6 of 8 ambiguity controls. The
[advance criteria](design.md) required 24 and 8. Keep this reader out of automated
trace grading. This test measures the reader's reliability. It gives no estimate of
Inkling's accuracy or how it represents state.

| Style | Both values, either order / 12 | Correct assignments / 12 | Both notes correct / 6 |
|---|---:|---:|---:|
| Initials | 11 | 11 | 5 |
| Spaced names | 12 | 12 | 6 |
| Joined names | 12 | 11 | 5 |
| Equations | 12 | 10 | 4 |
| Total | 47 | 44 | 20 of 24 |

All 24 notes with answers in mention order passed. When the requested order was
reversed, three responses copied the numbers in mention order and one returned
two nulls. For example, given “nectar52, mauve20” and asked for mauve then nectar,
the reader returned [52, 20]. Counting only the presence of both values would
give credit for that error. The reader handled all four unlabelled controls but
missed two of the four controls with one bin missing.

There were no request errors, invalid outputs or cutoffs. The small fixed sample
cannot establish a general effect of notation. Use exact, ordered answers for
the primary benchmark. Keep any counts of numbers in written traces descriptive.

## Reproduction

The [raw replies](replies.jsonl) and [digest](sha256.json) were pushed at
`169015e8` before grading. The [report](report.json) records 6,941 input and
481 output tokens. The estimate of $0.0008384 uses the rates in the design.
The provider invoice may round differently. Only synthetic fragments were sent.

From the repository root, reproduce the counts locally without an API call.

```python
import hashlib
import json
from pathlib import Path

from competition.state_tracking.binding_probe import rows, score
from competition.state_tracking.readout import load

d = Path("competition/state_tracking/results/binding-probe-1")
p = d / "replies.jsonl"
assert hashlib.sha256(p.read_bytes()).hexdigest() == json.loads((d / "sha256.json").read_text())[p.name]
assert score(rows(), load(p)) == json.loads((d / "report.json").read_text())["result"]
```
