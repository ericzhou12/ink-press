# One job reproduces the previous state-tracking result

On December 7, the unchanged E-GRPO-1 checkpoint 71 used **41.46% fewer generated tokens**
than the release and was shorter on all 180 paired attempts. The entire set of 360 outputs
reproduced [DEV-EVAL-1](../dev-eval-1/seeds-1-2.md) on answer text, reasoning, finish
reason and both token counts. Count these observations once. This checks repeatability
across job layouts on the same 60 development questions and three sampling seeds.
It adds no new questions or training seeds and cannot isolate the effect of the reward.

## Release → GRPO

| Sampling seed | Correct | Cutoffs | Mean generated tokens | Mean credit | Mean seconds per request |
|---|---:|---:|---:|---:|---:|
| 0 | 58 → 59 | 2 → 0 | 383.68 → 225.92 | 0.50041 → 0.69379 | 69.00 → 46.59 |
| 1 | 59 → 60 | 1 → 0 | 387.47 → 228.18 | 0.49549 → 0.70289 | 69.78 → 48.00 |
| 2 | 60 → 60 | 0 → 0 | 390.25 → 225.75 | 0.49186 → 0.70605 | 70.47 → 48.61 |
| All | 177 → 179 | 3 → 0 | 387.13 → 226.62 | 0.49592 → 0.70091 | 69.75 → 47.73 |

Three answers became correct and one became wrong. Both arms completed all requests.
Cutoffs and errors receive zero credit. Correct answers earn the fraction of the 768-token
budget left. The mean paired gain was **+0.20499** with a 95% bootstrap interval of
[+0.16970, +0.23628], resampling the ten question sets with all seeds together.
The fixed model order makes the timing comparison descriptive.

## Evidence

The [registered design](design.md) used one H200, minimal reasoning effort and temperature
0.7. The [worker](job.json) ran the release first and then loaded the adapter. Its
[completion record](finished.json) shows 21,255 seconds in total. The [progress log](progress.log)
keeps only counts, input verification and timing. The [nine raw file hashes](sha256.json)
and replies were pushed at 335511a4 before the [audit](audit.json). Modal's hourly report through the final partial hour assigned **$31.36** of
metered compute to this job against its $50 allowance. The workspace showed $0 billed
at the December 7, 13:12 UTC check. The initial $31.79 change was workspace-wide and
can include billing lag and usage outside this application.

To verify from the repository root, run

```bash
python -m competition.state_tracking.paired_readout competition/state_tracking/results/paired-dev-1
```
