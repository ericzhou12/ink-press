# Do three training seeds save tokens on the same fresh problems?

Registered December 8 before launch. The headline comparison varies decoding seeds
on one trained model. This separate development check holds decoding fixed and
varies training. It cannot measure variation over new training pools or show
accuracy equivalence. Seed 0 remains the candidate regardless of the outcome.

## Two jobs

Rex collects on MIT Engaging. Each job requests one interruptible H200, four CPUs
and 96 GB for at most three hours, with a December 9 08:00 Eastern deadline.
No commercial services, retries, requeues, replacement runs or gap filling.
Keep DETAIL-1 separate and leave room for the public adapter rehearsal.

- Reference runs the pinned release, then the original E-GRPO-1 adapter at step 71.
- Replication trains a new adapter with the same Halo offline GRPO recipe and
  pool, changing only the training seed to 3 and the output directory. Require
  the original train and validation hashes, one epoch, 71 steps and a distinct
  weight digest. Evaluate the archived ordinary seed 2 adapter from RANK-DIRECTION-1,
  then the new seed 3 adapter. Do not read or resume the cancelled seed 1 jobs.

All arms use local Inkling 2 Mini fcd43a42 on the pinned Hopper image, default
passes, minimal effort, temperature 0.7, decoding seed 0, cap 768, one request at
a time. Use [the 36 prompts](inputs.jsonl) in order. SHA-256 is
`8237d2c7fb9cbdc7df6019bca0ad8a77c10169198fce987795599ee2fa239eb5`.
The [roster](roster.py) uses development seed 81203, six sets at six depths with
12 operations each. Check IDs, normalized prompts and programs after renaming
against the pool, headline dev questions, scale probe and weight edit. This is
a fresh sample from familiar templates. Only IDs and messages reach inference.
The training script reads the original training pool only.

## Interpretation fixed before collection

Preserve raw responses and receipts privately before grading. Require four arms
of 36 ordered replies with matched prompt token counts, no failed requests, no
retries and valid hashes. Incomplete collection means no verdict. Count
cutoffs, malformed replies and unexpected tool calls as wrong. Use the original
exact answer checker and 768-token efficiency credit. Report correct counts,
cutoffs, mean generated tokens and mean credit for each arm, paired gains and
losses vs release, and token savings overall and on all-four successes.
Report each seed's paired mean credit change and its 95% interval by resampling
six whole sets 2,000 times with seed 0. No pooling across training seeds.

Call the savings consistent on this sample only if all three adapters use at
least 20% fewer generated tokens overall than release, use fewer tokens on
the nonempty common successes, and lose at most one correct answer each on
net. Report every failed condition. This is a descriptive screen. Two seeds
already existed, only one is newly trained, and worker and seed are partially
confounded. No claim about the population of training seeds or a new headline.
