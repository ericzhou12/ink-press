# Does brevity survive twice as many state updates?

MIT-LENGTH-1, December 7. Earlier comparisons trained and scored checkpoint 71 on
12 operations. The earlier [scale probe](../probe-st-2/design.md) evaluated only the
hosted release. This pilot compares the release and its unchanged GRPO adapter in the
same local inference environment on new lists of 24 operations. Neither model sees answers.

## Registration

Use development item seed 71024, three sets, four bins, 18 queries and prefix both IDs
with `ml1-`. Depths are 2, 4, 8, 12, 16 and 20 within each set. Check normalized questions
and programs after canonical bin renaming against all 300 pool items and 90 scale items.
Freeze the [roster builder and scorer](../../mit_length.py) before launch.

| File | SHA-256 |
|---|---|
| Full sorted-key JSONL, retained locally | `a246f235b377438dae83269dcb62c4f3b3bc8a38e1575f198ded6e78cc05ed25` |
| IDs and messages for inference | `46a54c36c1b61ee7d58d2fca1aadb388a0aa768b13befa80d32008d9dec4de70` |
| E-GRPO-1 checkpoint 71 weights | `452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee` |
| Adapter configuration | `878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0` |

One interruptible H200 on MIT Engaging, four CPUs, 96 GiB, maximum 3.5 hours.
The [worker](infer.sh) verifies the bundle and [shared assets](expected-assets.json),
then runs two fresh processes inside Halo Hopper 1.3.0. Use the pinned release
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` first, then checkpoint 71.
Use sampling seed zero, temperature 0.7, minimal reasoning, one request at a time
and 1,536 generated tokens. No requeue, retries or backfill. Keep partial replies on
interruption and report incompleteness. Preserve raw replies and hashes before scoring.

## Interpretation

Report exact correct counts, gains, losses, cutoffs, mean generated tokens overall and
on the common correct subset, depth breakdown and credit at 1,536. A correct answer
earns the fraction of that budget remaining. Malformed and truncated answers are wrong.
Require all 18 valid pairs. A directionally favorable pilot requires no net accuracy loss
and fewer tokens both overall and on a nonempty common correct subset. Report a reversal
or failure of any condition. The budget differs from the 12-step benchmark. Three sets
and one sampling seed support descriptive results only. This is a length generalization
check on familiar templates and cannot establish performance on unrelated tasks.
