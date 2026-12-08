# Which parts of a new question have appeared in training?

This is a retrospective audit of prompts only. The reference is the 282 questions used for
gradient updates. The 18 validation questions are excluded. Each comparison uses all 60
scheduled questions, including any with a missing reply. No model outcome determines inclusion.

| Compared with one training question | Development | Held out |
|---|---:|---:|
| Largest fraction of distinct word 5-grams shared, including the system message | 5/167 | 1/133 |
| Same maximum using only the user message | 4/162 | 0 |
| Questions matching a full 12-step operation pattern | 0/60 | 0/60 |
| Questions matching the pattern of the steps the answer depends on | 19/60 | 20/60 |

The only held-out five-word sequence also found in a training prompt is the shared system
message. The [text check](../../../role_conflict/near_duplicates.py) lowercases the messages
and takes consecutive groups of five words or numbers, ignoring punctuation. The denominator
is the number of distinct groups in the evaluation prompt, recomputed for each comparison.

For the operation check, drop counts and amounts, keep the queried bin fixed, and allow any
one-to-one renaming of the other three bins. A swap can name its two bins in either order.
A copy or move has a direction. Compare the operations in order, first using all twelve,
then keeping only the [steps that determine the answer](../../machine.py).

| Number of steps that matter | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| Development matches out of ten | 10 | 9 | 0 | 0 | 0 | 0 |
| Held-out matches out of ten | 10 | 9 | 1 | 0 | 0 | 0 |

Short patterns recur by construction. At depth one the relevant step must be a copy or
a swap. Finding that step among twelve remains part of the task. A pattern match does
not require the same numbers, wording, position, distractors or answer. These splits
test new wordings and full lists within a shared task. They cannot establish that the
model learned entirely new operations or that it memorized a particular solution.

Reproduce from the repository root without inference or downloads.

```bash
python -BS -m competition.state_tracking.prompt_overlap
```
