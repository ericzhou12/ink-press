# Does the token saving survive new arithmetic sequences?

**Yes, within this generator.** On 23 matched held-out questions whose arithmetic sequence was
absent from all 300 training and validation prompts, the release averaged 409 generated tokens
and GRPO averaged 236. GRPO used fewer tokens on all 22 questions both answered correctly.
Two more eligible questions lack pairs. This is a retrospective analysis of existing replies.

## What the task actually requires

Every queried count depends on a **single starting count**. A transfer moves a specified constant.
A copy replaces the old value. A swap exchanges the two values. No operation combines two
unknown counts. A solver can trace the target backwards through copies and swaps, recording
additions, subtractions and doublings, then replay those operations forward on one initial value.
It still has to find the right updates among the distractors.

This gives a stricter definition of repetition than matching named operations up to bin renaming
in the [earlier audit](../prompt-overlap/README.md). Drop names, amounts, initial values and
the routing operations. Encode a move as subtraction at the source or addition at the destination.
For example, adding four, copying that value into another bin and doubling the copy has the
same arithmetic string as receiving a fixed transfer and doubling. Both give `+D`.

The 282 prompts used for updates and 18 validation prompts collapse to 141 distinct strings.
We asked which evaluation strings never occur in that set, then applied a stronger exclusion
that also removes any contiguous substring of any of those 141 strings. The second test is nested.
Neither test considers model replies when assigning membership. Both were designed after the
overall results were known.

## Release and submitted adapter

| Sample | Eligible questions | Matched attempts | Right, release → GRPO | Mean generated tokens | Saved | GRPO shorter on joint successes |
|---|---:|---:|---:|---:|---:|---:|
| Development | 21/60 | 63/63 | 62 → 63 | 386.9 → 224.8 | 41.9% | 62/62 |
| Held out | 25/60 | 23/25 | 22 → 23 | 409.2 → 236.2 | 42.3% | 22/22 |
| Fresh draw | 14/36 | 14/14 | 14 → 14 | 378.1 → 240.1 | 36.5% | 14/14 |
| Development, exclude substrings | 14/60 | 42/42 | 41 → 42 | 399.9 → 220.1 | 45.0% | 41/41 |
| Held out, exclude substrings | 15/60 | 14/15 | 13 → 14 | 399.1 → 232.2 | 41.8% | 13/13 |
| Fresh draw, exclude substrings | 6/36 | 6/6 | 6 → 6 | 381.0 → 232.7 | 38.9% | 6/6 |

Development has three decoding seeds per question. Other panels use decoding seed zero.
The last three rows reuse a subset of the first three. All rows use the original checkpoint.
On the 14 new arithmetic strings in the fresh draw, training seeds 0, 2 and 3 saved 36.5%,
38.2% and 37.5%, respectively. They got all 14 answers right. They share the same training pool.

Removing the one release cutoff on the 23 held-out pairs leaves a 40.1% saving on joint successes.
Giving every missing release reply the maximum possible credit and every missing GRPO reply zero
still leaves a gain of at least 0.127 credit across the 25 eligible questions. This bound accounts
for missing replies only. It is not a confidence interval.

## Where supervision wins

On the 21 eligible development questions at decoding seed 0, three methods got every question right.
The adapter trained on selected model replies averaged 333.2 tokens, GRPO 222.2 and the supervised
adapter trained on program-written states after every step 118.2. That last adapter was shorter on
all 21. Recording a state only every second step reduced the mean further to 87.2, with only 8/21
correct. On the 23 eligible held-out pairs, GRPO and the selected-reply adapter each got 23 right,
with 236.2 and 363.5 tokens respectively. No held-out result for program-written traces is implied.

The data support shorter work on new arrangements of familiar operations. The eligible prompts skew
toward deeper dependencies. These comparisons cannot isolate the effect of novelty, rule out learning
shorter fragments, identify the model's internal algorithm, or establish tracking of interacting quantities.
A direct test would require an operation whose output depends on more than one starting value.

## Reproduction

From the project root, with no model or network access, run

```sh
python -BS -m competition.state_tracking.arithmetic_transfer
```

[Readout](readout.json) includes depth counts, matched comparisons, cutoffs and missing-data bounds.
[Tests](../../test_arithmetic_transfer.py) independently propagate symbolic strings forward and
compare against the backward solver. The solver checks the numerical answer against both the full
interpreter and the stored key. Data come from the original [development](../dev-eval-1/),
[held-out](../heldout-1/) and [training-seed](../seed-stability-1/) comparisons.
