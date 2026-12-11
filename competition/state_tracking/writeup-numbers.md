# Numbers for the writeup

Written by `python -m competition.state_tracking.writeup_numbers`, which first checks every value against
its file under `competition/state_tracking/results/`. Do not edit by hand. A number is shown rounded; the
file holds the full value.

## 1. Trained task, three sampling seeds on 60 questions, one training seed

| Number | Shown | Read from |
|---|---:|---|
| release, right of 180 | 177 | `paired-dev-1/audit.json` → `pooled.release.right_count` |
| adapter, right of 180 | 179 | `paired-dev-1/audit.json` → `pooled.adapter.right_count` |
| release, replies cut off of 180 | 3 | `paired-dev-1/audit.json` → `pooled.release.cut_off` |
| adapter, replies cut off of 180 | 0 | `paired-dev-1/audit.json` → `pooled.adapter.cut_off` |
| release, score | 0.496 | `paired-dev-1/audit.json` → `pooled.release.mean_credit` |
| adapter, score | 0.701 | `paired-dev-1/audit.json` → `pooled.adapter.mean_credit` |
| score difference, paired | 0.205 | `paired-dev-1/audit.json` → `pooled.paired.difference` |
| score difference, interval low | 0.1697 | `paired-dev-1/audit.json` → `pooled.paired.interval.0` |
| score difference, interval high | 0.2363 | `paired-dev-1/audit.json` → `pooled.paired.interval.1` |
| release, mean generated tokens | 387.13 | `paired-dev-1/audit.json` → `pooled.release.mean_generated_tokens` |
| adapter, mean generated tokens | 226.62 | `paired-dev-1/audit.json` → `pooled.adapter.mean_generated_tokens` |
| release, mean seconds a reply | 69.75 | `paired-dev-1/audit.json` → `pooled.release.mean_seconds` |
| adapter, mean seconds a reply | 47.73 | `paired-dev-1/audit.json` → `pooled.adapter.mean_seconds` |
| fewer generated tokens, adapter against release | 41% | one less `paired-dev-1/audit.json` → `pooled.adapter.mean_generated_tokens` over `paired-dev-1/audit.json` → `pooled.release.mean_generated_tokens` |
| fewer seconds a reply, adapter against release | 32% | one less `paired-dev-1/audit.json` → `pooled.adapter.mean_seconds` over `paired-dev-1/audit.json` → `pooled.release.mean_seconds` |

## 2. Held-out questions of the trained task, one sampling seed

| Number | Shown | Read from |
|---|---:|---|
| questions all three models answered | 54 | `heldout-1/readout.json` → `common_items.release.graded` |
| release, right of 54 | 49 | `heldout-1/readout.json` → `common_items.release.exact` |
| supervised adapter, right of 54 | 51 | `heldout-1/readout.json` → `common_items.sft.exact` |
| adapter, right of 54 | 54 | `heldout-1/readout.json` → `common_items.grpo.exact` |
| release, mean generated tokens | 453 | `heldout-1/readout.json` → `common_items.release.generated_tokens_mean` |
| supervised adapter, mean generated tokens | 398 | `heldout-1/readout.json` → `common_items.sft.generated_tokens_mean` |
| adapter, mean generated tokens | 250 | `heldout-1/readout.json` → `common_items.grpo.generated_tokens_mean` |
| adapter less release, score | 0.2635 | `heldout-1/readout.json` → `paired.grpo_vs_release.difference` |

## 3. The reward's assignment sets the length on the task, training seed 2

| Number | Shown | Read from |
|---|---:|---|
| questions | 60 | `rank-direction-1/readout.json` → `triplets` |
| short-first, right | 59 | `rank-direction-1/readout.json` → `arms.ordinary.right` |
| permuted, right | 59 | `rank-direction-1/readout.json` → `arms.permuted.right` |
| reversed, right | 46 | `rank-direction-1/readout.json` → `arms.reversed.right` |
| short-first, mean generated tokens | 222 | `rank-direction-1/readout.json` → `arms.ordinary.mean_tokens` |
| permuted, mean generated tokens | 393 | `rank-direction-1/readout.json` → `arms.permuted.mean_tokens` |
| reversed, mean generated tokens | 594 | `rank-direction-1/readout.json` → `arms.reversed.mean_tokens` |
| short-first less permuted, score | 0.2104 | `rank-direction-1/readout.json` → `differences.ordinary_minus_permuted.credit.difference` |
| its interval, low | 0.1598 | `rank-direction-1/readout.json` → `differences.ordinary_minus_permuted.credit.interval.0` |
| its interval, high | 0.2635 | `rank-direction-1/readout.json` → `differences.ordinary_minus_permuted.credit.interval.1` |

## 4. Off the task, the adapter against the release, one seed each

| Number | Shown | Read from |
|---|---:|---|
| Reasoning Gym: release, right of 100 | 95 | `gym-transfer-1/readout.json` → `primary_100.release_right` |
| Reasoning Gym: adapter, right of 100 | 95 | `gym-transfer-1/readout.json` → `primary_100.adapter_right` |
| Reasoning Gym: right for the release alone | 3 | `gym-transfer-1/readout.json` → `primary_100.only_release_right` |
| Reasoning Gym: right for the adapter alone | 3 | `gym-transfer-1/readout.json` → `primary_100.only_adapter_right` |
| Reasoning Gym: release, mean generated tokens | 471 | `gym-transfer-1/readout.json` → `primary_100.release_tokens` |
| Reasoning Gym: adapter, mean generated tokens | 354 | `gym-transfer-1/readout.json` → `primary_100.adapter_tokens` |
| Reasoning Gym: token difference | -117 | `gym-transfer-1/readout.json` → `primary_100.token_difference` |
| Reasoning Gym: its interval, low | -175 | `gym-transfer-1/readout.json` → `primary_100.token_difference_interval.0` |
| Reasoning Gym: its interval, high | -65 | `gym-transfer-1/readout.json` → `primary_100.token_difference_interval.1` |
| CRUXEval-O: questions | 64 | `crux-o-2/readout.json` → `readout.arms.release.graded` |
| CRUXEval-O: release, right | 59 | `crux-o-2/readout.json` → `readout.arms.release.correct` |
| CRUXEval-O: adapter, right | 60 | `crux-o-2/readout.json` → `readout.arms.grpo.correct` |
| CRUXEval-O: release, mean generated tokens | 389 | `crux-o-2/readout.json` → `readout.arms.release.generated_tokens` |
| CRUXEval-O: adapter, mean generated tokens | 288 | `crux-o-2/readout.json` → `readout.arms.grpo.generated_tokens` |
| Math: problems | 50 | `math-guard-1/readout.json` → `release.all.graded` |
| Math: release, share right | 0.9 | `math-guard-1/readout.json` → `release.all.right` |
| Math: adapter, share right | 0.92 | `math-guard-1/readout.json` → `e-grpo-1.all.right` |
| easy controls: release, passed of 100 | 100 | `../../role_conflict/results/general-controls-1/paired_e-grpo-1.json` → `strict.overall.release_pass` |
| easy controls: adapter, passed of 100 | 100 | `../../role_conflict/results/general-controls-1/paired_e-grpo-1.json` → `strict.overall.candidate_pass` |
| Math: release, mean generated tokens | 665 | `math-guard-1/readout.json` → `release.all.mean_generated_tokens` |
| Math: adapter, mean generated tokens | 537 | `math-guard-1/readout.json` → `e-grpo-1.all.mean_generated_tokens` |
| Reasoning Gym: fewer generated tokens | 25% | one less `gym-transfer-1/readout.json` → `primary_100.adapter_tokens` over `gym-transfer-1/readout.json` → `primary_100.release_tokens` |
| CRUXEval-O: fewer generated tokens | 26% | one less `crux-o-2/readout.json` → `readout.arms.grpo.generated_tokens` over `crux-o-2/readout.json` → `readout.arms.release.generated_tokens` |
| Math: fewer generated tokens | 19% | one less `math-guard-1/readout.json` → `e-grpo-1.all.mean_generated_tokens` over `math-guard-1/readout.json` → `release.all.mean_generated_tokens` |

## 5. Off the task, the reward's assignment moves length, training seed 2

| Number | Shown | Read from |
|---|---:|---|
| short-first, right of 100 | 99 | `reward-transfer-1/readout.json` → `primary_100.ordinary_right` |
| permuted, right of 100 | 97 | `reward-transfer-1/readout.json` → `primary_100.permuted_right` |
| short-first, mean generated tokens | 323 | `reward-transfer-1/readout.json` → `primary_100.ordinary_tokens` |
| permuted, mean generated tokens | 470 | `reward-transfer-1/readout.json` → `primary_100.permuted_tokens` |
| token difference | -147 | `reward-transfer-1/readout.json` → `primary_100.token_difference` |
| its interval, low | -193 | `reward-transfer-1/readout.json` → `primary_100.token_difference_interval.0` |
| its interval, high | -105 | `reward-transfer-1/readout.json` → `primary_100.token_difference_interval.1` |
| short-first, right within 768 tokens | 95 | `reward-transfer-1/readout.json` → `primary_100.right_within_768_tokens.ordinary` |
| permuted, right within 768 tokens | 83 | `reward-transfer-1/readout.json` → `primary_100.right_within_768_tokens.permuted` |
| registered test passed | yes | `reward-transfer-1/readout.json` → `primary_100.passed` |
| fewer generated tokens, short-first against permuted | 31% | one less `reward-transfer-1/readout.json` → `primary_100.ordinary_tokens` over `reward-transfer-1/readout.json` → `primary_100.permuted_tokens` |

## 6. Against supervised training

| Number | Shown | Read from |
|---|---:|---|
| held-out pairs with the supervised adapter | 56 | `heldout-1/readout.json` → `paired.grpo_vs_sft.both_graded` |
| held-out: adapter less supervised, score | 0.1893 | `heldout-1/readout.json` → `paired.grpo_vs_sft.difference` |
| held-out: its interval, low | 0.1395 | `heldout-1/readout.json` → `paired.grpo_vs_sft.interval.0` |
| held-out: its interval, high | 0.2469 | `heldout-1/readout.json` → `paired.grpo_vs_sft.interval.1` |
| Reasoning Gym: adapter, right of 100 | 95 | `gym-sft-1/readout.json` → `primary_100.grpo_right` |
| Reasoning Gym: supervised adapter, right of 100 | 98 | `gym-sft-1/readout.json` → `primary_100.sft_right` |
| Reasoning Gym: right for the supervised adapter alone | 4 | `gym-sft-1/readout.json` → `primary_100.only_sft_right` |
| Reasoning Gym: right for the adapter alone | 1 | `gym-sft-1/readout.json` → `primary_100.only_grpo_right` |
| Reasoning Gym: supervised adapter, mean generated tokens | 419 | `gym-sft-1/readout.json` → `primary_100.sft_tokens` |
| Reasoning Gym: token difference, adapter less supervised | -65 | `gym-sft-1/readout.json` → `primary_100.token_difference` |
| Reasoning Gym: its interval, low | -105 | `gym-sft-1/readout.json` → `primary_100.token_difference_interval.0` |
| Reasoning Gym: its interval, high | -24 | `gym-sft-1/readout.json` → `primary_100.token_difference_interval.1` |
| Reasoning Gym: registered test passed | no | `gym-sft-1/readout.json` → `primary_100.passed` |
| development, right within 256 tokens of 180: release | 17 | `dev-budget-frontier/summary.json` → `release_comparison.baseline.correct_at_cap.256` |
| development, right within 256 tokens of 180: adapter | 145 | `dev-budget-frontier/summary.json` → `release_comparison.grpo.correct_at_cap.256` |
| development seed 0, right within 256 of 60: best-reply supervised | 9 | `dev-budget-frontier/summary.json` → `sft_comparison_seed_zero.baseline.correct_at_cap.256` |
| development seed 0, right within 256 of 60: scratchpad supervised | 58 | `dev-budget-frontier/summary.json` → `scratchpad_comparisons_seed_zero.c1-sft-2.baseline.correct_at_cap.256` |
| development seed 0, right within 256 of 60: adapter | 48 | `dev-budget-frontier/summary.json` → `sft_comparison_seed_zero.grpo.correct_at_cap.256` |

## 7. What guards against a wider reading

| Number | Shown | Read from |
|---|---:|---|
| 24-step lists: release, right of 18 | 18 | `mit-length-1/readout.json` → `pooled.release.right` |
| 24-step lists: adapter, right of 18 | 17 | `mit-length-1/readout.json` → `pooled.adapter.right` |
| 24-step lists: release, mean generated tokens | 668 | `mit-length-1/readout.json` → `pooled.release.mean_tokens` |
| 24-step lists: adapter, mean generated tokens | 351 | `mit-length-1/readout.json` → `pooled.adapter.mean_tokens` |
| held-out steps with every updated number written | 635 | `written-updates/readout.json` → `heldout-1.first.arms.e-grpo-1.all.hits` |
| held-out steps | 648 | `written-updates/readout.json` → `heldout-1.first.arms.e-grpo-1.all.steps` |
| steps the answer does not depend on, with every updated number written | 299 | `written-updates/readout.json` → `heldout-1.first.arms.e-grpo-1.off_path.hits` |
| steps the answer does not depend on | 308 | `written-updates/readout.json` → `heldout-1.first.arms.e-grpo-1.off_path.steps` |
| a separate adapter trained on the answer alone: registered bar met | no | `silent-rl-1/readout.json` → `registered_bar.met.grpo` |
| that separate adapter: share right without writing at 4 steps, less the release | -0.02 | `silent-rl-1/readout.json` → `paired_difference_in_share_right.grpo minus release.4.difference` |
| that separate adapter: the same at 6 steps | -0.01 | `silent-rl-1/readout.json` → `paired_difference_in_share_right.grpo minus release.6.difference` |
| adapter less the release at reasoning effort 0.02, score | 0.1727 | `effort-screen-2/readout.json` → `paired_difference_in_credit.e-grpo-1 at minimal minus release at 0.02.difference` |
| BF16 merge, first sample: share of changed entries rounded away | 0.77 | `adapter-geometry/rounding.json` → `groups.all.zero_fraction` |
| BF16 merge, first sample: cosine with the intended update | 0.72 | `adapter-geometry/rounding.json` → `groups.all.cosine` |
| BF16 merge, second sample: share of changed entries rounded away | 0.76 | `adapter-geometry/rounding-check.json` → `groups.all.zero_fraction` |
| BF16 merge, second sample: cosine with the intended update | 0.71 | `adapter-geometry/rounding-check.json` → `groups.all.cosine` |
| FP32 merge, second sample: changed entries rounded away | 105 | `adapter-geometry/rounding-check.json` → `groups.fp32_control.rounded_to_zero` |
| training and validation questions the arithmetic audit read | 300 | `arithmetic-transfer/readout.json` → `reference_prompts` |
| distinct sequences of arithmetic among them | 141 | `arithmetic-transfer/readout.json` → `unique_reference_paths` |
| held-out questions with a sequence none of them has | 25 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.eligible_prompts` |
| of those, answered by both models | 23 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.matched` |
| release, right of those 23 | 22 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.comparison.right` |
| adapter, right of those 23 | 23 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.grpo.right` |
| release, mean generated tokens on those 23 | 409 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.comparison.mean_tokens` |
| adapter, mean generated tokens on those 23 | 236 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.grpo.mean_tokens` |
| questions both have right on which the adapter is shorter | 22 | `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.joint_shorter` |
| reward comparison: replies whose text could be compared | 56 | `rank-direction-1/text.json` → `counts.included` |
| of those, replies whose text after the step numbers is shorter | 56 | `rank-direction-1/text.json` → `counts.body_shorter` |
| generated tokens saved over those pairs | 8562 | `rank-direction-1/text.json` → `counts.paired_saving` |
| of which in the text after the step numbers | 6579 | `rank-direction-1/text.json` → `counts.body_saving` |
| 24-step lists: fewer generated tokens | 47% | one less `mit-length-1/readout.json` → `pooled.adapter.mean_tokens` over `mit-length-1/readout.json` → `pooled.release.mean_tokens` |
| held-out questions with new arithmetic: fewer generated tokens | 42% | one less `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.grpo.mean_tokens` over `arithmetic-transfer/readout.json` → `heldout_vs_release.absent.comparison.mean_tokens` |

## 8. Method and reproduction

| Number | Shown | Read from |
|---|---:|---|
| release, direct answers right on chains of 1 step | 0.99 | `probe-st-2/readout.json` → `request_2_ladder.1.right` |
| release, direct answers right on chains of 2 steps | 0.62 | `probe-st-2/readout.json` → `request_2_ladder.2.right` |
| release, direct answers right on chains of 4 steps | 0.12 | `probe-st-2/readout.json` → `request_2_ladder.4.right` |
| release, direct answers right on chains of 6 steps | 0.05 | `probe-st-2/readout.json` → `request_2_ladder.6.right` |
| training questions | 282 | `pool-st-1/manifest.json` → `rows_built.grpo.training_groups` |
| training replies | 2256 | `pool-st-1/manifest.json` → `rows_built.grpo.training_completions` |
| optimizer steps | 71 | `e-grpo-1/manifest.json` → `observed.optimizer_steps` |
| seconds of the training job with the model load | 1965 | `e-grpo-1/manifest.json` → `observed.seconds_whole_job_with_model_load` |
| seconds of the training command from a clean checkout | 1599 | `mit-rehearse-1/readout.json` → `training_command_seconds` |
| the retrained weights are the submitted ones | yes | `mit-rehearse-1/readout.json` → `identical_weights` |

## 9. Three training seeds on 36 new questions of the trained task, sampling seed 0

| Number | Shown | Read from |
|---|---:|---|
| release, right of 36 | 36 | `seed-stability-1/readout.json` → `arms.release.correct` |
| seed 0, the submitted adapter, right of 36 | 36 | `seed-stability-1/readout.json` → `arms.seed0.correct` |
| seed 2, right of 36 | 36 | `seed-stability-1/readout.json` → `arms.seed2.correct` |
| seed 3, trained for this check, right of 36 | 36 | `seed-stability-1/readout.json` → `arms.seed3.correct` |
| release, mean generated tokens | 387.61 | `seed-stability-1/readout.json` → `arms.release.mean_tokens` |
| seed 0, mean generated tokens | 238.58 | `seed-stability-1/readout.json` → `arms.seed0.mean_tokens` |
| seed 2, mean generated tokens | 234.75 | `seed-stability-1/readout.json` → `arms.seed2.mean_tokens` |
| seed 3, mean generated tokens | 233.83 | `seed-stability-1/readout.json` → `arms.seed3.mean_tokens` |
| seed 0 less the release, score | 0.194 | `seed-stability-1/readout.json` → `vs_release.seed0.credit_change` |
| seed 0 less the release, score, interval low | 0.169 | `seed-stability-1/readout.json` → `vs_release.seed0.credit_interval.0` |
| seed 0 less the release, score, interval high | 0.222 | `seed-stability-1/readout.json` → `vs_release.seed0.credit_interval.1` |
| the 60 development questions at sampling seed 0: adapter less the release, score | 0.193 | `paired-dev-1/audit.json` → `by_seed.0.paired.difference` |
| the 60 development questions at sampling seed 0: interval low | 0.151 | `paired-dev-1/audit.json` → `by_seed.0.paired.interval.0` |
| the 60 development questions at sampling seed 0: interval high | 0.237 | `paired-dev-1/audit.json` → `by_seed.0.paired.interval.1` |
| seed 2 less the release, score | 0.199 | `seed-stability-1/readout.json` → `vs_release.seed2.credit_change` |
| seed 3 less the release, score | 0.2 | `seed-stability-1/readout.json` → `vs_release.seed3.credit_change` |
| smallest share of tokens a seed saved on one set | 0.31 | `seed-stability-1/readout.json` → `descriptive_sets.ss1-dev-bins-0003.fraction_saved.seed0` |
| largest share of tokens a seed saved on one set | 0.47 | `seed-stability-1/readout.json` → `descriptive_sets.ss1-dev-bins-0004.fraction_saved.seed2` |
| the rule fixed before collection is met | yes | `seed-stability-1/readout.json` → `consistent_on_sample` |
| seed 0: fewer generated tokens | 38% | one less `seed-stability-1/readout.json` → `arms.seed0.tokens` over `seed-stability-1/readout.json` → `arms.release.tokens` |
| seed 2: fewer generated tokens | 39% | one less `seed-stability-1/readout.json` → `arms.seed2.tokens` over `seed-stability-1/readout.json` → `arms.release.tokens` |
| seed 3: fewer generated tokens | 40% | one less `seed-stability-1/readout.json` → `arms.seed3.tokens` over `seed-stability-1/readout.json` → `arms.release.tokens` |

## 10. Questions that ask for the sum of two bins, ten programs, sampling seed 0

| Number | Shown | Read from |
|---|---:|---|
| requests | 80 | `two-sources-1/independent_recount.json` → `requests` |
| one starting count: adapter, right of 40 | 40 | `two-sources-1/independent_recount.json` → `one_source.adapter.replies_right` |
| one starting count: release, right of 40 | 38 | `two-sources-1/independent_recount.json` → `one_source.release.replies_right` |
| two starting counts: adapter, right of 40 | 40 | `two-sources-1/independent_recount.json` → `two_sources.adapter.replies_right` |
| two starting counts: release, right of 40 | 39 | `two-sources-1/independent_recount.json` → `two_sources.release.replies_right` |
| one starting count: release, cut off | 2 | `two-sources-1/independent_recount.json` → `one_source.release.cut_off` |
| two starting counts: release, cut off | 1 | `two-sources-1/independent_recount.json` → `two_sources.release.cut_off` |
| one starting count: adapter, cut off | 0 | `two-sources-1/independent_recount.json` → `one_source.adapter.cut_off` |
| two starting counts: adapter, cut off | 0 | `two-sources-1/independent_recount.json` → `two_sources.adapter.cut_off` |
| one starting count: adapter, mean generated tokens | 287 | `two-sources-1/independent_recount.json` → `one_source.adapter.mean_generated_tokens` |
| one starting count: release, mean generated tokens | 501 | `two-sources-1/independent_recount.json` → `one_source.release.mean_generated_tokens` |
| two starting counts: adapter, mean generated tokens | 282 | `two-sources-1/independent_recount.json` → `two_sources.adapter.mean_generated_tokens` |
| two starting counts: release, mean generated tokens | 485 | `two-sources-1/independent_recount.json` → `two_sources.release.mean_generated_tokens` |
| one starting count: queries the adapter solved of 10 | 10 | `two-sources-1/independent_recount.json` → `one_source.adapter.queries_solved` |
| one starting count: queries the release solved of 10 | 8 | `two-sources-1/independent_recount.json` → `one_source.release.queries_solved` |
| two starting counts: queries the adapter solved of 10 | 10 | `two-sources-1/independent_recount.json` → `two_sources.adapter.queries_solved` |
| two starting counts: queries the release solved of 10 | 9 | `two-sources-1/independent_recount.json` → `two_sources.release.queries_solved` |
| one starting count: share of tokens saved where both are right | 0.41 | `two-sources-1/independent_recount.json` → `one_source.token_saving_both_right` |
| two starting counts: share of tokens saved where both are right | 0.41 | `two-sources-1/independent_recount.json` → `two_sources.token_saving_both_right` |
| the registered contrast | -1 | `two-sources-1/independent_recount.json` → `contrast` |

## 11. Instruction following on 80 IFEval prompts, minimal effort, sampling seed 0

| Number | Shown | Read from |
|---|---:|---|
| prompts | 80 | `ifeval-1/readout.json` → `prompts` |
| release, prompts with every instruction met | 68 | `ifeval-1/readout.json` → `first.met` |
| adapter, prompts with every instruction met | 69 | `ifeval-1/readout.json` → `second.met` |
| difference in the share met, adapter less release | 0.0125 | `ifeval-1/readout.json` → `met_difference.difference` |
| its interval, low | -0.05 | `ifeval-1/readout.json` → `met_difference.interval.0` |
| its interval, high | 0.075 | `ifeval-1/readout.json` → `met_difference.interval.1` |
| release, replies cut off | 7 | `ifeval-1/readout.json` → `first.by_status.cut_off` |
| adapter, replies cut off | 2 | `ifeval-1/readout.json` → `second.by_status.cut_off` |
| release, missed after a normal stop | 5 | `ifeval-1/readout.json` → `first.by_status.missed` |
| adapter, missed after a normal stop | 9 | `ifeval-1/readout.json` → `second.by_status.missed` |
| single instructions asked | 121 | `ifeval-1/readout.json` → `first.instructions_asked` |
| release, single instructions followed | 104 | `ifeval-1/readout.json` → `first.instructions_followed` |
| adapter, single instructions followed | 107 | `ifeval-1/readout.json` → `second.instructions_followed` |
| instructions on length | 21 | `ifeval-1/readout.json` → `first.by_family.length_constraints.asked` |
| release, instructions on length followed | 17 | `ifeval-1/readout.json` → `first.by_family.length_constraints.followed` |
| adapter, instructions on length followed | 16 | `ifeval-1/readout.json` → `second.by_family.length_constraints.followed` |
| release, mean generated tokens | 753 | `ifeval-1/readout.json` → `first.mean_generated_tokens` |
| adapter, mean generated tokens | 582 | `ifeval-1/readout.json` → `second.mean_generated_tokens` |

## 12. Changing the queried bin on 18 fresh histories, sampling seed 0

| Number | Shown | Read from |
|---|---:|---|
| release, first right of 36 | 36 | `query-switch-1/readout.json` → `first.release.right` |
| adapter, first right of 36 | 35 | `query-switch-1/readout.json` → `first.grpo.right` |
| release, later right of 36 | 36 | `query-switch-1/readout.json` → `later.release.right` |
| adapter, later right of 36 | 36 | `query-switch-1/readout.json` → `later.grpo.right` |
| release, pairs solved of 36 | 36 | `query-switch-1/readout.json` → `solved_pairs.release` |
| adapter, pairs solved of 36 | 35 | `query-switch-1/readout.json` → `solved_pairs.grpo` |
| release, all four right of 18 | 18 | `query-switch-1/readout.json` → `all_four.release` |
| adapter, all four right of 18 | 17 | `query-switch-1/readout.json` → `all_four.grpo` |
| release, later tokens | 13330 | `query-switch-1/readout.json` → `later.release.tokens` |
| adapter, later tokens | 7900 | `query-switch-1/readout.json` → `later.grpo.tokens` |
| combined rule met | no | `query-switch-1/readout.json` → `supports_sample_criterion` |
| fjord after step 9 | 25 | `query-switch-1/example.json` → `state.9.fjord` |
| krill after step 9 | 8 | `query-switch-1/example.json` → `state.9.krill` |
| fjord after step 10 | 8 | `query-switch-1/example.json` → `state.10.fjord` |
| krill after step 10 | 25 | `query-switch-1/example.json` → `state.10.krill` |
| fjord after step 11 | 16 | `query-switch-1/example.json` → `state.11.fjord` |
| krill after step 11 | 25 | `query-switch-1/example.json` → `state.11.krill` |
| fjord after step 12 | 16 | `query-switch-1/example.json` → `state.12.fjord` |
| krill after step 12 | 20 | `query-switch-1/example.json` → `state.12.krill` |
| fjord first, adapter answer | 20 | `query-switch-1/example.json` → `replies.first.grpo` |
| fjord third, adapter answer | 16 | `query-switch-1/example.json` → `replies.third.grpo` |
| fjord first, release answer | 16 | `query-switch-1/example.json` → `replies.first.release` |
| fjord third, release answer | 16 | `query-switch-1/example.json` → `replies.third.release` |
| fewer tokens on later targets both solved | 40.7% | one less `query-switch-1/readout.json` → `later_joint_success.grpo.tokens` over `query-switch-1/readout.json` → `later_joint_success.release.tokens` |
