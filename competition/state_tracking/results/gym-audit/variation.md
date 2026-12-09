# Would harder questions make correctness matter more during training?

**Average accuracy is a poor screen for this purpose.** Six task settings in the two hosted
probes fell within a proposed 60–85% accuracy band. They had 35 misses among 144 replies.
Of those misses, 29 were cutoffs. Only two of 36 questions had both a correct answer and a
normally stopped answer that failed the checker. For neither question was the shortest
normally stopped answer wrong.

That distinction matters in group-relative training. Four successes on one question and
four failures on another average 50% correct. A binary correctness reward has no variation
within either group. A length bonus may still distinguish the successes. A cutoff alongside a
success can also provide useful signal, but it cannot tell us whether a reward discouraged a
short, confidently stated mistake.

## Recount of archived release replies

Each group contains four draws of one question in one probe. The last two rows are separate
selections from the first row. Each setting contributes six questions.

| Selection | Groups | Correct replies | Cutoffs | Both right and stopped miss | Same, all four stopped | A stopped miss beats some right reply on length | A stopped miss beats every right reply on length |
|---|---:|---:|---:|---:|---:|---:|---:|
| All 42 graded settings | 252 | 647/1,008 | 314 | 14 | 9 | 9 | 6 |
| Six settings at 60–85% | 36 | 109/144 | 29 | 2 | 1 | 1 | 0 |
| Seven settings proposed for training | 42 | 166/168 | 2 | 0 | 0 | 0 | 0 |

A stopped miss means the model stopped normally and the archived checker withheld full
credit. We compare generated tokens strictly. A tie for shortest does not count as a win.
The last two columns require both kinds of answer. These comparisons do not assume a particular
future reward budget or estimate a change in weights.

The [key audit](README.md) found that all four apparent misses in one time-interval question
were correct responses to a bad key. This example lies inside the accuracy band. The table
preserves the registered grades. Across the full archive, 43 replies were stopped misses and
four had an API finish reason of `error`. The latter do not count as normal stops.
[Probe one](../gym-probe-1/design.md) left two unstable tasks ungraded, excluding 48 replies.
[Probe two](../gym-probe-2/design.md) reused IDs, so each probe is joined separately. Three
question texts recur. The group counts are descriptive, with no independence assumption.

## Implication for a new calibration

Before training, check the fraction of groups with both a correct and an independently
verified incorrect completion, and how often the planned reward changes a preference for a
shorter mistake. Check token limits too. A correct answer beyond a clipped reward budget may
earn zero. Keep calibration prompts out of training and reserve fresh task families for testing.
These four-draw hosted probes cannot predict exact frequencies for eight local draws.

Run `python -BS -m competition.state_tracking.gym_variation` from the checkout. The
[recount](../../gym_variation.py) verifies file digests, joins by prompt and sampling seed
within each probe, and uses saved grades. It calls no model and reads no evaluation replies.
