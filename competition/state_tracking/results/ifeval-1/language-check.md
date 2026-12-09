# The same text can get different IFEval scores

Pre-grading audit, December 9. Two synthetic checks changed verdict when we changed the
language detector seed. Neither a model completion nor a model score was used here.

The [pinned checker](https://github.com/google-research/google-research/blob/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval/instructions.py)
calls `langdetect.detect` for the response language and for English uppercase and lowercase.
The case checks can return early when the case itself is wrong. The
[package documentation](https://pypi.org/project/langdetect/1.0.9/) warns that short or ambiguous
text can give different readings and recommends fixing the detector seed before use.
The generation seed in the [design](design.md) controls a different random process.

Of 80 locked prompts with 121 instructions, **14 distinct prompts** have one of these
checks. Seven ask for lowercase English, three for uppercase English and four specify the
language. These are counts of possible calls. The number of actual scores that would
change is unknown. They are not 14 failures.

## Synthetic replay

| Check | Text | Seed 0 | Seed 1 | Seed 0 again |
|---|---|---|---|---|
| Lowercase English | `please continue` | Fail | Pass | Fail |
| Response language English | `please continue` | Fail | Pass | Fail |
| Uppercase English | `THIS IS AN ENGLISH SENTENCE.` | Pass | Pass | Pass |

Two fresh Python processes returned this same table. The synthetic examples were deliberately
chosen to exhibit ambiguity and a stable control. They do not estimate its prevalence.
We used Python 3.13.9, langdetect 1.0.9, six 1.17.0, nltk 3.8.1, absl-py 2.3.1 and
immutabledict 4.2.1. The [local wrapper](../../detail_panel.py) verifies all three upstream
module digests. No sentence tokenizer data is needed for these three checks.

The grading wrapper now fixes the seed before every check, as recorded in
[the amendment](design.md#checker-environment). To replay the original variation without
changing that wrapper, call the same pinned checkers directly in a fresh process. The last
check below also verifies that the wrapper overrides an externally supplied seed of 1.
Run from the repository root in the checker environment, outside any real grading process.

```python
import json

from langdetect import DetectorFactory

from competition.state_tracking.detail_panel import follows, require_ifeval

registry = require_ifeval()
checks = [
    ("change_case:english_lowercase", {}, "please continue"),
    ("language:response_language", {"language": "en"}, "please continue"),
    ("change_case:english_capital", {}, "THIS IS AN ENGLISH SENTENCE."),
]


def run(seed, wrapped=False):
    DetectorFactory.seed = seed
    result = []
    for name, kwargs, response in checks:
        if wrapped:
            item = {"instruction_id_list": [name], "kwargs": [kwargs], "prompt": "Synthetic check."}
            result.extend(follows(item, response))
        else:
            instruction = registry.INSTRUCTION_DICT[name](name)
            instruction.build_description(**kwargs)
            result.append(bool(instruction.check_following(response)))
    return result


first, other, again = run(0), run(1), run(0)
assert first == again == run(1, wrapped=True)
print(json.dumps([first, other, again]))
```

To reproduce the coverage count from the original Google `input_data.jsonl`, place the
following code in a Python process with that file in its working directory and the checkout
on the import path. It reads no generated replies.

```python
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from competition.state_tracking.detail_panel import IFEVAL_SHA256
from competition.state_tracking.ifeval_panel import build_items

raw = Path("input_data.jsonl").read_bytes()
assert sha256(raw).hexdigest() == IFEVAL_SHA256["input_data.jsonl"]
items = build_items(list(map(json.loads, raw.splitlines())))
kinds = {"change_case:english_lowercase", "change_case:english_capital", "language:response_language"}
names = [item["expected"]["instruction_id_list"] for item in items]
print(len(names), sum(map(len, names)), sum(bool(kinds.intersection(row)) for row in names))
print(Counter(name for row in names for name in row if name in kinds))
```

## Decision for the grading owner

We recommended fixing `DetectorFactory.seed = 0` before the first detection, using the same
environment for both arms and recording the package versions. This is a reproducibility
recommendation made before handoff. Eric's side owns the actual grade. There is no change
to the roster, instructions, model settings or decision thresholds. Never select a detector
seed by comparing model scores.
