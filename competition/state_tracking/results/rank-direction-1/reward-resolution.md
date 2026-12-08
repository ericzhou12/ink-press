# What did the 768-token reward change?

On the **fixed training replies**, every integer reward budget from **677 through 1,536**
produces the same 2,256 normal rank scores as 768. This is a retrospective input audit.
It leaves the generation limit, the evaluation score and all model measurements alone.

The [recipe](../../inkling2-mini-offline-grpo-lora.yaml) uses Halo's
[default](../../../../halo/configs/grpo_offline.py) `quantile_norm` with best-completion
emphasis off. Halo [groups the replies](../../../../halo/trainers/grpo/offline/group_rows.py)
and [maps each midrank to a normal score](../../../../halo/trainers/grpo/objective/advantages.py).
Changing reward magnitudes without changing ranks or ties leaves this input to the loss unchanged.

## The boundary

A correct reply of length *n* earns max(0, 1 − *n* / *B*). Errors earn zero. In these
282 groups the resulting ranks at 768 exactly match ranking every correct reply above
every error and preferring shorter correct replies, with ties for equal lengths.

In an all-correct group only the longest distinct length can reach zero without introducing
a new tie. The budget must exceed the **second-longest distinct** length. In a mixed group
it must exceed the longest correct length, since an error already occupies zero.
The tightest case has two long correct replies of 676 and 818 tokens. At 676 both earn
zero. At 677 the first outranks the second again.

| Reward budget on the same replies | 384 | 512 | 640 | 676 | 677 | 768 | 1,536 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Groups with changed ranks or ties | 106 | 7 | 1 | 1 | 0 | 0 | 0 |

## Why keep the correctness check?

Ranking purely by length would leave 2,242 of the 2,256 scores unchanged. The differences
are concentrated in the two groups containing errors. Four scores switch sign. Two of the
three incorrect replies would receive positive advantages, including a 291-token mistake
that was the shortest of its group. Conversely, correctness alone gives constant rewards
in 280 groups, which the recipe drops.

This separates two claims. The intervention tests **which replies receive higher ranks**.
It cannot identify a uniquely effective linear slope or show that training without a
correctness check would preserve accuracy. Even a few sign changes could matter. This
audit does not compare gradients, fitted policies or new generations.

Reproduce from the checkout root with
`python -BS -m competition.state_tracking.reward_resolution`. The input builder verifies the
original train and validation digests. Only the 282 training groups enter these counts.

## Did the one shuffle still favor short answers?

The shuffled training input had a small tilt toward **longer** correct answers. Its
within-question correlation between hosted length and advantage was **+0.01936**.
For scale, independent uniform shuffles of the correct rewards within each question
have mean zero and standard deviation **0.02254**. The fixed shuffle was 0.86 standard
deviations above zero. Short-first reached the minimum **−0.81001** and long-first
the maximum **+0.80758** for this statistic. Many other assignments are possible.

Compute normal scores on all eight replies first. Keep wrong replies fixed. Within
each question center the correct lengths and their scores separately to get x and y.
The pooled correlation denominator stays fixed. Matching sorted x to sorted y maximizes
their dot product and reversing one order minimizes it. Under a uniform permutation
of n correct positions, the dot product has variance sum(x²) × sum(y²) / (n − 1)
by sampling without replacement. Add the variances across questions and divide their
square root by the pooled denominator. This includes tied scores.

This retrospective calculation describes one feature of the training inputs. It
provides neither a significance test nor replications of training with other shuffles.
