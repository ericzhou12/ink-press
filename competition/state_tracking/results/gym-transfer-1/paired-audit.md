# Both models scored 95, with six changes in which answers were right

The [registered comparison](design.md) passed. On the 100 primary questions,
the adapter used 35,426 generated tokens against 47,108 for the release,
a saving of 24.8%. The mean paired change was −116.82 tokens per question,
with a 95% bootstrap interval of −174.60 to −64.73. The threshold allowed
a loss of two correct answers. One seed on this sample cannot establish
equal accuracy.

## What changed under the 1,536-token limit

| Outcome | Questions | Release cutoffs | Adapter cutoffs |
| --- | ---: | ---: | ---: |
| Both right | 92 | 0 | 0 |
| Only the adapter right | 3 | 3 | 0 |
| Only the release right | 3 | 0 | 0 |
| Both wrong | 2 | 1 | 1 |

Every new success came on a question where the release ran out of tokens.
Every lost success was a shorter, normally finished wrong answer from the
adapter. The two models hit the cap on different questions.

On the 92 shared successes, generated tokens fell from 38,988 to 30,076
(22.86%). On the 95 questions where both finished, 95 answers were right
for the release and 92 for the adapter. These comparisons select questions
using model outcomes. They help explain the totals but cannot predict what
the release would have answered with a larger budget.

One task, string splitting, accounts for 5,446 of the 11,682 tokens saved
(46.6%). Leaving it out yields 35,582 versus 29,346 tokens and 88 versus 87
correct over 90 questions. Every registered one-task omission still gives
a negative upper interval bound for the token change. The three tasks kept
apart from the seven training candidates have an interval spanning zero.
The 20 questions susceptible to constant answers stay outside all totals above.

## Scope of the recount

The [audit tests](../../test_gym_transfer_readout.py) use the two exported
grade files at `a172009a` and the blind archive at `ed5577b0`. They verify
the archive, match grades to reply IDs and rebuild the primary and separate
tables, all task and subgroup tables, all ten omissions and the decision.
They use the recorded verdicts without loading the answer roster or rerunning
the task checkers. The cutoff breakdown and contribution of string splitting
are exploratory.

Run `python -m pytest -q competition/state_tracking/test_gym_transfer_readout.py`
from the repository root.
