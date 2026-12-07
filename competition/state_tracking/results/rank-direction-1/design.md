# Does the direction of the reward change how much Inkling writes?

December 7, before training. This is a new, prospective development experiment.
Only the input checks have run. The incomplete SHUFFLE-1 experiment stays closed.
No checkpoint from this study is a candidate for submission.

## Intervention

Use the [original training pool](../pool-st-1/manifest.json). Keep all 282 prompts, eight replies per
prompt, reply order, per-prompt reward multisets and 18 validation groups. The three wrong replies keep
zero. Two correct replies over 768 tokens have zero original credit and remain eligible for reassignment.

- Ordinary uses the original credit, floored at zero, which favors short correct replies.
- Permuted assigns correct replies in seed order the rewards of correct donors sorted by the SHA-256
  digest of `rank-direction-1/0/{item_id}/{seed}`. Use this one assignment, including fixed points.
- Reversed pairs correct recipients sorted by increasing length with correct donors sorted by increasing
  credit. Break ties by increasing sampling seed on each side. This favors longer correct replies.

Rebuild outside the checkout with `python -m competition.state_tracking.rank_direction --out NEW_DIRECTORY`.
The [audit](audit.json) pins the files, including the donor indices, and the original recipe before overrides.
The [builder](../../rank_direction.py) verifies the input and split hashes.

## What the input checks establish

Center length and Halo's default normal rank score separately within each prompt's correct replies.
For the pooled centered values the correlation is −0.810, +0.019 and +0.808 respectively. This measures
the change in the training signal. No model behavior has yet been measured.

Equal lengths occur within 63 training groups. Reversal separates at least one tied pair in 52 groups.
On the 215 all-correct groups with distinct positive rewards, reversing gives exactly opposite normal
scores up to floating point rounding. All groups are retained for training. Rank normalization cannot
identify whether the original linear formula beats another reward with the same ranks.

Weighting scores by hosted token counts gives means of −0.0969, +0.0024 and +0.0967, even though the
unweighted mean is identical. Reassigning scores changes how many tokens carry each sign. Actual DAPO
updates also depend on tokenization, per-step normalization, probability weights and log-probability
clamping. The experiment cannot isolate these effects or establish a specific internal mechanism.

## Fixed training and evaluation

Train all three arms separately at seed 2 with fresh paths and the same
[offline GRPO recipe](../../inkling2-mini-offline-grpo-lora.yaml), changing only the data path, seed and
output location. Use the pinned Inkling release, one H200 per arm and Halo Hopper 1.3.0. Require one
epoch and 71 optimizer steps. Retain only the final checkpoint for evaluation. Record any deviations.

Evaluate only the 60 DEV-EVAL-1 questions, item seed 0, roster SHA-256
`90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf`, sampling seed 0, minimal effort,
three native passes, temperature 0.7, 768 generated tokens and one request at a time. Preserve raw replies
and hashes before scoring. Require 60 complete triplets with no request errors. Report incompleteness
without replacing missing replies. A cutoff is an observed failure. No other evaluation data enter.

## Decision rule

The primary contrast is mean efficiency credit for ordinary minus permuted. Use
`budgets.paired_credit_difference` with permuted first, ordinary second, resampling ten whole question
sets 2,000 times at seed 0 for a 95% interval. Require its lower endpoint above zero, fewer mean generated
tokens and at most one fewer correct answer overall for ordinary. Otherwise report which conditions failed.
Report each arm's correct count, cutoffs, gains and losses, and mean lengths both overall and on the
questions all three got right. Publish all three pairwise differences in the private readout.

The secondary prediction is increasing mean length from ordinary through permuted to reversed on both
subsets. Show cutoff transitions separately. If the ordering occurs only because of truncation, it gives
no evidence of longer successful solutions. This is one training seed and one permutation on known
development questions. The interval describes variation across question sets only.

## Launch conditions

Require confirmed ownership, a fresh credit check and a bounded direct detached worker for each arm.
Use one container, no retries, committed progress and fresh start markers. Stop on mismatched hashes.
Do not reuse or backfill the cancelled study.
