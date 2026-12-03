# How much does a shorter cap buy on the base model?

Across the hosted development traces, all 191 correct low-effort pairs still finish under 64 generated tokens. Censoring the long tails removes 40,180 output tokens (84.4%). Accordingly, a new direct-answer adapter should beat the base **at the same cap** before a reduction in tokens can be attributed to training.

Each cell below uses the same 600 pairs across 50 development tasks and three sampling seeds. The counts below 2,048 are retrospective calculations on completions recorded at 2,048. The 2,048 row is observed. This table contains no trained model.

| Output cap | Minimum effort, successful pairs | Minimum effort, output tokens | Default reasoning, successful pairs | Default reasoning, output tokens |
|---:|---:|---:|---:|---:|
| 32 | 188–189 | 6,287 | 0 | 38,400 |
| 64 | 191 | 7,444 | 0 | 76,800 |
| 128 | 191 | 9,094 | 0 | 151,459 |
| 256 | 191 | 12,053 | 45 | 257,748 |
| 512 | 191 | 17,583 | 303–304 | 352,168 |
| 1,024 | 191 | 28,335 | 434 | 423,816 |
| 2,048 | 191 | 47,624 | 489 | 465,864 |

**Calculation.** Charge the lesser of the recorded completion length and the cap for every item, including failures. A pair survives if both original responses earned strict credit and both finish within budget. Where a successful response ends exactly at the simulated cap, the interval distinguishes enforcing length before accepting its stop versus accepting that stop. No recorded response in either mode ended at exactly 64. At 2,048 all boundary cases were already marked length-limited. The default reasoning mode's 1,024-token cap loses 55 pairs relative to its original cap; its observed 2,048 score should not be used as a cap-matched control for a 1,024 experiment.

**Limits.** A hosted provider may change generation when the request specifies a different budget. Shorter-cap values assume unchanged prefixes. These tables report generated tokens on saved completions. Latency, input cost, retries, and differences between hosted and local implementations are outside this calculation. The available hashes and run provenance are in the [manifest](manifest.json). Reproduce the table from the repository root with `python -m competition.role_conflict.cap_replay`.
