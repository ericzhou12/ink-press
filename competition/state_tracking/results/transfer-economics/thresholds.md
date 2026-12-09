# Does the reward still help if we change how we score speed?

**Yes for the controlled reward comparison on these 100 questions.** At 512
generated tokens, the model trained to favor shorter correct replies had
finished 81 answers correctly. The model trained with the same rewards
shuffled among correct replies had finished 64. We checked every integer
threshold from 0 through 1,536. The first model led at 1,500 thresholds
and tied at the other 37. It never fell behind, even when we removed any
one of the ten tasks and repeated the whole comparison.

![Correct-answer leads by threshold. The reward control stays nonnegative. The seed-0 model falls behind supervised training at 1,070 tokens.](thresholds.png)

These are three comparisons on the **same** 100 primary Reasoning Gym questions.
All replies had a 1,536-token allowance. Count a reply once its full generated
length fits, including the final answer. Mistakes and cutoffs never count.
This retrospective analysis does not predict what happens if a model knows
about a shorter allowance or is forced to stop earlier.

| Comparison | 256 | 512 | 768 | 1,024 | 1,536 |
|---|---:|---:|---:|---:|---:|
| [Short reward vs shuffled, seed 2](../reward-transfer-1/paired-audit.md) | 48 vs 42 | 81 vs 64 | 95 vs 83 | 99 vs 88 | 99 vs 97 |
| [Entry vs release](../gym-transfer-1/paired-audit.md) | 45 vs 42 | 71 vs 64 | 87 vs 78 | 94 vs 90 | 95 vs 95 |
| [Entry vs supervised](../gym-sft-1/paired-audit.md) | 45 vs 44 | 71 vs 65 | 87 vs 82 | 94 vs 93 | 95 vs 98 |

## The conclusion survives a different scoring curve

Give each correct answer a nonnegative value that can stay flat or fall as
it gets longer. Give mistakes and cutoffs zero. Use the same value function
for every question. The controlled reward result holds for **every** such
function on this panel. A strict win can become a tie.

To see why, let C(b) count correct replies finished by b tokens. If the
value at length b is v(b), set v(1537) = 0. Total value is the sum of
C(b) × [v(b) − v(b+1)] over b from 0 to 1,536. The weights are all
nonnegative. If one model's count is never lower, its value cannot be
lower either. The project's linear score is a special case. Summing the
controlled comparison's differences through 1,535 gives 13,420, the same
numerator as the [full charge for errors](../reward-transfer-1/sensitivity.md).

This argument concerns scores that reward correct answers. It does not cover
a separate penalty for a confidently wrong answer, actual latency or a cost
charged for every token spent on failures. The [failure cost analysis](failure-cost.md)
counts all generated tokens and varies the penalties for cutoffs and wrong answers.

## Where it stops holding

The two seed-2 runs held training replies and seed fixed. They used one
permutation and one decoding seed. The chosen entry uses seed 0. Its lead
over the release lasts from 33 through 1,404 tokens, with ties elsewhere.
Against supervised training it leads from 33 through 1,054, ties from
1,055 through 1,069 and trails from 1,070 onward. The supervised model
wins on final accuracy. The entry still fails the registered accuracy guard.

| First model never behind at any threshold | Drop one task | Drop two tasks |
|---|---:|---:|
| Short reward vs shuffled | 10/10 | 43/45 |
| Entry vs release | 8/10 | 31/45 |
| Entry vs supervised | 0/10 | 1/45 |

Dropping any single task leaves the short reward strictly ahead throughout
88–1,477 tokens. Dropping both chain-sum tasks produces a one-answer
deficit at 130 and 135. Dropping AB and string splitting produces a
one-answer deficit from 1,338 onward. These are all the reversals for the
reward comparison after removing two tasks. This explains why an advantage
on [average credit](task-mix.md) need not hold at every threshold.

The thresholds are nested views of saved replies. The omissions overlap.
Neither is a set of independent replications. We excluded the separate 20
controls, kept the existing grades and made no model calls. The exact
crossings are descriptive and should not be used to pick a new limit.

## Reproduction

From the repository root run `python -BS -m competition.state_tracking.transfer_budgets`.
The [recount](../../transfer_budgets.py) verifies the sealed inputs and grade
exports. Each interval lists both inclusive endpoints and a sign of +1, 0 or
−1 for the first model. The [tests](../../test_transfer_budgets.py) independently
count sorted lengths for all thresholds and omissions. With Matplotlib installed,
`python -m competition.state_tracking.plot_transfer_budgets thresholds.png`
rebuilds the figure.
