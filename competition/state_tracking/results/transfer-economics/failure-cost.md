# When are the shorter replies worth the mistakes?

The submitted GRPO adapter saved 6,496 generated tokens over supervised training
on 100 Reasoning Gym questions. It also missed three more answers. **That is
about 2,165 tokens saved per extra failure.** If fixing a failure takes one
extra generation allowance of 1,536 tokens, GRPO still uses less work overall.
If it takes two allowances, supervised training uses less.

We asked how a user might value the difference after seeing these results.
We varied the assumed cost of a mistake on the saved answers. Actual repair
costs remain unknown.

## One model, one attempt, two ways to fail

A caller sees a length cutoff immediately. An answer that ends normally can
still be wrong. The following totals count all generated tokens, even those
in failed attempts. Every row covers the same ten tasks, with ten questions
per task. The 20 separate controls stay out.

| Comparison | Model | Correct | Wrong at normal stop | Cut off | Tokens |
|---|---|---:|---:|---:|---:|
| Candidate | Original release | 95 | 1 | 4 | 47,108 |
| Candidate | Supervised | 98 | 2 | 0 | 41,922 |
| Candidate | Submitted GRPO | 95 | 4 | 1 | 35,426 |
| Reward assignment | Shuffled | 97 | 0 | 3 | 46,994 |
| Reward assignment | Short-first | 99 | 1 | 0 | 32,328 |

Let W be the additional work associated with a wrong normal stop and C the work
after a cutoff, both expressed in generated tokens. We assume 0 ≤ C ≤ W.
Add W for each wrong normal stop and C for each cutoff. Prompts within each
question are the same. This omits training, switching and latency and makes
no assumption that a retry would succeed. The project's efficiency score
instead gives every failure zero credit, regardless of how many tokens it used.

- Against **supervised training**, the candidate saves 6,496 − 2W − C.
  With W = C, the two models tie at 6,496/3. With C = 0, they tie at W = 3,248.
  Charging one extra allowance per failure leaves GRPO ahead by 1,888.
  Charging two leaves supervised training ahead by 2,720. The candidate
  [missed the original accuracy requirement](../gym-sft-1/paired-audit.md).
- Against the [release](../gym-transfer-1/paired-audit.md), the candidate saves
  11,682 − 3(W − C). Despite matching 95 right, the candidate loses when a
  wrong normal stop costs over 3,894 tokens more than a cutoff. The supervised model
  saves 5,186 − W + 4C against the release.
- At [training seed 2](../reward-transfer-1/paired-audit.md), rewarding shorter
  correct answers saves 14,666 − W + 3C against shuffling the same rewards.
  It wins for every equal penalty on this roster. A much larger penalty for
  an unflagged error can reverse even that comparison. The claimed effect
  of reward assignment rests on a single shuffle at a different seed.

For comparison, on the [180 inventory attempts](../paired-dev-1/README.md)
GRPO saved 28,893 generated tokens and exchanged three cutoffs for one
normally finished error. Its saving is 28,893 − W + 3C. The inventory cap
was 768. We keep the development attempts separate from transfer.

## How easily can the workload change the conclusion?

Start with each task at 10%. Keep all ten questions equally weighted within
each task. Move as little weight as possible between tasks until the models
tie. A move from 10% to 8% on one task and 10% to 12% on another shifts
two percentage points. The table gives the minimum shift in percentage points.

| First model vs second | W = C = 0 | W = C = 1,536 | W = C = 3,072 | W = 3,072 and C = 1,536 |
|---|---:|---:|---:|---:|
| Submitted GRPO vs supervised | 18.34 | 6.18 | 5.18† | 2.26† |
| Submitted GRPO vs release | 34.21 | 14.58 | 9.54 | 10.23 |
| Supervised vs release | 28.40 | 15.64 | 9.97 | 8.40 |
| Short-first vs shuffled | No tie | 27.97 | 17.31 | 16.84 |

† The second model starts ahead. Everywhere else the first model starts
ahead. With zero penalties, short-first used fewer tokens on every task
than shuffled, so no mix can produce a tie.

At W = C = 1,536, moving just over **6.18 percentage points** from binary
alternation to backward spelling erases the candidate's lead over supervised
training. The advantage per question is 151.6 on the former and −153.7 on
the latter. Moving 18.88 / (151.6 + 153.7) of total weight closes the average
gap of 18.88. The switch can happen even though the candidate still leads
after any single task is dropped and the rest are weighted equally.

The controlled reward comparison needs a larger change at the same penalty.
Move the entire shares of string splitting and `ab`, then about 7.97 points
of counting bits, all to backward spelling. That last task would now make up
about 38% of requests. These are examples of sensitivity to task choice.
They say nothing about how common these tasks are in practice.

| At W = C = 1,536 | First model costs less after dropping one task | After dropping two |
|---|---:|---:|
| Submitted GRPO vs supervised | 10/10 | 39/45 |
| Submitted GRPO vs release | 10/10 | 45/45 |
| Supervised vs release | 10/10 | 45/45 |
| Short-first vs shuffled | 10/10 | 45/45 |

These omissions overlap and give no independent replications. We chose the
penalties for illustration after seeing the totals. They use zero, one or
two extra generation allowances. An application that can verify every output
cheaply may value a wrong answer quite differently.

## Check the calculation

The loss is linear in task weights. Orient each difference toward the model
that starts ahead. To reduce its lead fastest, shift weight from the largest
difference to the smallest. Exhaust each source before moving to the next.
Any transfer between less extreme tasks closes less of the gap per unit of
weight. The total moved is half the sum of the absolute changes in task shares,
also called total variation distance.

The [calculation](../../failure_cost.py) reads only the three pinned Gym
aggregate reports. It reconstructs integer totals, checks the repeated GRPO
row by task and excludes both controls. The [tests](../../test_failure_cost.py)
check that the proposed transfers attain a tie and match an independent lower
bound on the distance. Output includes the exact fractions for each move,
the counts of wins and ties, and the extremes of every omission comparison.

```sh
python -BS -m competition.state_tracking.failure_cost
```
