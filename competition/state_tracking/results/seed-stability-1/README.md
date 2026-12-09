# All three training seeds used 38–40% fewer tokens on 36 fresh questions

All three GRPO adapters and the original release answered **36 of 36** correctly.
The [registered consistency check](design.md) passed for every adapter. Each
saved at least 20% overall, used fewer tokens on shared successes and lost at
most one correct answer on net. There were no gains, losses, cutoffs, malformed
replies or tool calls. The shared successes therefore cover the entire sample.

| Training seed | Correct | Generated tokens | Mean per reply | Saved vs release | Mean credit | Paired credit change (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| Release | 36/36 | 13,954 | 387.61 | — | 0.49530 | — |
| 0 (candidate) | 36/36 | 8,589 | 238.58 | 38.45% | 0.68934 | +0.19405 [0.16923, 0.22204] |
| 2 | 36/36 | 8,451 | 234.75 | 39.44% | 0.69434 | +0.19904 [0.17357, 0.23437] |
| 3 (new) | 36/36 | 8,418 | 233.83 | 39.67% | 0.69553 | +0.20023 [0.17578, 0.23003] |

Correct replies earn the fraction of the 768-token allowance left. A wrong
answer earns zero. With accuracy at ceiling, all differences in credit here
come from length. The intervals resample six whole sets 2,000 times and are
coarse. They describe variation across these sets. Training-seed uncertainty remains open.

## Savings within each matched set

Each set contains six distinct programs. They share starting counts, operation
types and amounts. Which bins the operations name varies with dependency depth.
The table shows the reduction in each set's total generated tokens relative
to the release. These descriptive comparisons share a baseline.

| Set | Release tokens | Seed 0 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|
| 0000 | 2,540 | 38.39% | 36.77% | 37.09% |
| 0001 | 1,932 | 39.23% | 40.37% | 40.22% |
| 0002 | 2,235 | 35.70% | 34.45% | 34.36% |
| 0003 | 2,304 | 31.08% | 33.64% | 36.33% |
| 0004 | 2,699 | 42.42% | 46.91% | 45.13% |
| 0005 | 2,244 | 43.36% | 43.58% | 44.30% |

The smallest reduction was 31.08% for seed 0 on set 0003. Shortening appeared
in every set, even though the size of the saving varied.

## What this adds

The [headline evaluation](../paired-dev-1/) varied decoding seeds for one
adapter. Here we fixed decoding at seed 0 and compared three training seeds
on the same new development prompts. Only seed 3 was trained for this study.
Seeds 0 and 2 already existed. All used the same training pool. Seed 0 remains
the candidate.

The result supports consistent shortening on these familiar 12-operation
templates. Perfect scores leave little room to detect differences in accuracy.
This study cannot establish accuracy equivalence, performance on harder tasks,
or stability across new training pools or hardware. The release and seed 0
ran in one job and seeds 2 and 3 ran in another on the same node, so differences
between jobs could also affect the comparison.

## Evidence and reproduction

Both [MIT jobs](launch.md) completed normally on December 8. The reference
job took 1 h 7 min 15 s. Replication took 1 h 32 min 4 s, including 1,964 seconds
to train seed 3. The [training and validation hashes](raw/replication/rows.sha256)
matched the original data. The [checkpoint record](raw/replication/checkpoint.json)
reports a new weight digest at step 71 after one epoch. The audit verifies
reported digests and receipts without downloading the weights.

The [reference](raw/reference/) and [replication](raw/replication/) replies
were preserved in `569f95ce` and `1b7b11c3` before scoring. All 144 requests
completed in order with matching prompt lengths. The [registered readout](readout.json)
and a local run of the [independent recount](../../seed_recount.py) agree on
the counts, savings, credit changes, intervals and verdict.

Run from the repository root with standard Python 3.12 or 3.13.

```bash
D=competition/state_tracking/results/seed-stability-1
python -BS -m competition.state_tracking.seed_stability_audit "$D/raw"
python -BS -m competition.state_tracking.seed_stability_readout "$D/raw" | cmp - "$D/readout.json"
```
