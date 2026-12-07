# SHUFFLE-1 • Does giving shorter correct answers higher ranks explain the savings?

Registered before either new adapter was trained. This is a mechanism check on development items.
The original inventory result was already known when we designed it.

## The intervention

The [original pool](../pool-st-1/manifest.json) has eight completions per question. After the
validation split, only two of the 282 training questions have both correct and incorrect replies.
With correctness alone, the trainer would drop the other 280 groups as constant. That changes
the data and number of updates as well as the reward.

Instead, keep every question, completion and position. Within each training question, list the
correct replies in seed order and give them the rewards of those same replies sorted by SHA-256 of
`shuffle-1/0/{item_id}/{seed}`. The three incorrect replies keep zero. The two correct replies
at or above the token cap participate even though their original credit is zero. Keep ties and
fixed points. Use one permutation, with no redraws. [permutations.jsonl](permutations.jsonl) gives
the zero-based donor position for each completion. Validation retains its original rewards.

The recipe uses Halo's default `quantile_norm` with best-completion emphasis off. It converts
each group's rewards to normal scores by rank, averaging ties. Permuting rewards preserves the
multiset of scores in every group. The intervention tests which reply receives which rank.
It cannot distinguish the linear reward formula from other formulas that give identical ranks.

To rebuild the files outside the checkout, run the following from its root with a fresh output path.

```sh
python -m competition.state_tracking.shuffle_reward --out NEW_DIRECTORY
```

The builder requires the original training and validation hashes to match. [audit.json](audit.json)
records the new files and two checks of the intervention. For each correct reply, subtract its
question's mean among correct replies from length, reward and normal score separately. Pool these
centered values and compute Pearson correlations. The length versus normal-score correlation
changes from −0.810 to +0.015. This measures the input to training only.

## Comparisons and interpretation

| Arm | Training seed | Reward | Status at registration |
|---|---:|---|---|
| e-grpo-1 | 0 | True | Reuse the existing checkpoint and saved development evaluation |
| shuffle-1 | 0 | Shuffled | New matched control |
| true-1 | 1 | True | New check on training variation |

Use the same [offline GRPO recipe](../../inkling2-mini-offline-grpo-lora.yaml), one epoch, pinned
release, H200 and Hopper 1.3.0 image as [e-grpo-1](../e-grpo-1/manifest.json). Use fresh dataset
and output names. Check all hashes before training. Expect 71 optimizer steps. Record the final
checkpoint only. Any mismatch in step count, row order or recipe outside the named differences
is a deviation to report. Training seed 1 can change the sampler order.

Use the same 60 development questions and sampling seed 0 as [DEV-EVAL-1](../dev-eval-1/design.md).
Lock the roster to `90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf`, minimal
effort, 768 generated tokens, temperature 0.7, native three passes, one request at a time.
Reuse the saved release and supervised comparisons. Preserve raw replies before grading.
No new held-out calls, model selection, retries or replacement samples.

Prediction for the primary comparison: the true reward at seed 0 yields fewer generated tokens
than the shuffle, stays within two percentage points of its accuracy or better, and beats it in
paired mean credit with the 95% interval above zero. Resample whole sets 2,000 times with seed 0.
Report the same comparison for seed 1 as a robustness check and report each arm against the
release and supervised adapter. Show accuracy, generated and total tokens, cutoffs, failures,
missing-pair bounds and credit. Require complete pairs for a positive conclusion. Separately
check whether the shuffled mean length falls inside the release's 95% whole-set bootstrap
interval. If both shorten, report how much shortening survives shuffling. If the true reward
does not beat the shuffle, leave the mechanism unresolved. One shuffle and two genuine training
seeds cannot establish stability across retraining.

## Resources

Proposed on Rex's separate Modal credits, $30 total planning ceiling for preparation, both
training runs and both evaluations. Confirm current credit coverage, payer and bounded resource
settings before any launch. Stop before any card exposure. This registration starts no jobs.
