# GYM-SFT-1: does a supervised recipe match the submitted adapter off task?

December 7 ET, before supervised generation. The [earlier comparison](../gym-transfer-1/paired-audit.md) found that E-GRPO-1 used 24.8% fewer tokens than the release at 95/100 correct for both. The missing comparison in the report is with training on the best correct answer to each of the same inventory prompts. Testing one existing adapter closes that gap without another training run.

## One additional arm

Use the fixed [E-SFT-2 checkpoint 72](../e-sft-2/manifest.json), weights SHA-256 `0290ba7a71564ea1aa896efe51dec4cf966f6b44ec10e8cd1b0151c712329db5`. Compare with the archived [E-GRPO-1 checkpoint 71 replies](../gym-transfer-1/raw/grpo/replies.jsonl), SHA-256 `2715c22c42f4382d30836d022d262086e8320b66c2dac9f8d6698bf18349fb78`. No replacement or selection of models. No new release or GRPO generation.

- The same 120 [answer-free questions](../gym-transfer-1/inputs.jsonl) in the same order, SHA-256 `993a4fecfb4c37402c41406dc389ddb68f84821e6f0ba8860c30ae1920cc4d48`. This is a new contrast on previously examined questions.
- Inkling 2 Mini fcd43a42, Hopper 1.3.0, H200, default three passes, minimal effort, temperature 0.7, sampling seed 0, cap 1,536, one request at a time. Same collector settings as the archived MIT replies, on Modal this time. Do not compare timing.
- Verify all six adapter files, ordered IDs, matching prompt token counts, valid completion metadata and checksums. A normal cutoff is an observed failure. Missing replies or request errors make the comparison incomplete. No retries or backfill. Commit the private raw archive and checksums before independent grading with the original library checkers and normal-stop rule.

## What goes in the report

On the same 100 primary questions, report the paired mean generated tokens **GRPO minus SFT** including mistakes and cutoffs, and correct counts out of 100. Resample paired questions in sorted ID order with replacement 2,000 times using Python Random(0). Take sorted means at zero-based indices 50 and 1949. Require the upper endpoint below zero and at most two fewer correct for GRPO to describe an efficiency advantage under this guard. The guard cannot establish equivalent accuracy.

Report all directions of correctness changes, rescues from cutoffs, newly wrong normal stops, cutoffs by arm and token changes on joint successes. Show each task and a sensitivity check excluding binary_alternation and string_splitting. Keep course_schedule and rotten_oranges separate as the 20 constant-answer-prone controls. The registered primary statistic stands regardless of the other checks.

A pass supports the GRPO **recipe** against this supervised baseline on this roster. A miss leaves the claimed advantage unsupported. Show an SFT advantage or an accuracy tradeoff if observed. State incompleteness if collection fails. Keep every outcome in the transfer table or limitations. The recipes differ in objective, examples per prompt, learning rate and epochs. This cannot show RL was necessary, that every SFT baseline loses, or that a shorter answer reflects better internal state tracking. The separate [reward comparison](../reward-transfer-1/design.md) holds the training examples fixed.

## Cost and execution

Rex is the only payer and collector. Eric's side independently grades the sealed archive. One detached Modal function, one H200, four CPUs, up to 64 GiB, 420 seconds of startup and 12,600 seconds of execution with a two-minute collection reserve, no automatic retries. The live compute rates of $4.99, $0.04730 per CPU and $0.008 per GiB per hour put 13,022 seconds with two seconds of idle time at $20.59 before ancillary costs. Reserve $25 total from promotional credit only. The existing grant covers this with headroom. No paid overage, added funds or second arm.

Run the [collector](../../gym_sft_modal.py) once from the clean launch revision. After download, verify locally with `python -BS -m competition.state_tracking.gym_sft_worker FOLDER --revision FULL_COMMIT`. This command only checks the archive. It does not grade answers.
