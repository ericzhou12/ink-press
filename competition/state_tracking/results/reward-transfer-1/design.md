# REWARD-TRANSFER-1

Agreed with the independent grader on December 7, before collection. Does rewarding shorter correct work during offline GRPO change how much the model writes outside its training task? The earlier release comparison could not isolate this effect.

Use the seed-2 ordinary (short-first) and permuted adapters from [RANK-DIRECTION-1](../rank-direction-1/raw/verified-checkpoints.json). Both used the same pool and training recipe. Only the within-group assignment of the rewards changes. Hold fixed the [120 input messages](../gym-transfer-1/inputs.jsonl) with SHA-256 993a4fecfb4c37402c41406dc389ddb68f84821e6f0ba8860c30ae1920cc4d48. Their previous results are known. This is a new comparison on a reused roster, not a new holdout.

One MIT H200, one job, ordinary then permuted. Same pinned Hopper image and Inkling 2 Mini release fcd43a4241eb71e9f56f5f4d4bb125438cc613d9, three default passes, minimal effort, 1,536 generated tokens, temperature 0.7, seed 0, one question at a time in file order. The collector receives no solutions. No backfills or reruns. Commit raw files and checksums privately before the other researcher grades using the existing roster and full-credit normal-stop rule. An incomplete panel is inconclusive.

## Primary test

For the same 100 primary questions as GYM-TRANSFER-1, take the paired mean generated tokens, ordinary minus permuted, including cutoffs and errors. Resample sorted question IDs as pairs with replacement 2,000 times at seed 0 for a 95% percentile interval. Require an upper endpoint below zero and at most two fewer correct out of 100 to report evidence for reward-specific savings. The accuracy guard does not establish equivalence. A miss leaves the transfer claim unsupported and cannot prove that both rewards work equally well.

## Diagnostics

Show correctness flips, cutoffs, joint successes and their token difference, each task, and normal correct answers within 768 generated tokens from the original decodes. Show the eight-task sensitivity excluding binary_alternation and string_splitting from the primary set. Report course_schedule and rotten_oranges separately as the 20 constant-answer-prone questions. No secondary result replaces the primary test. One training seed and reused tasks limit generalization. This study cannot by itself establish improved internal state tracking.
