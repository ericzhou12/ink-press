# E1 on the MIT site-and-date reading pilot

The release and the E1 adapter produced identical answer text on all 16 questions. Both gave the exact value and cited the correct record 15 times. Seven of eight two-question cases passed for both checkpoints. There were no gains or losses. At Cedar on May 3, both returned 15 baskets from the site record that took effect on May 4. The applicable network record gave 22 baskets. Both correctly switched to the site record for May 4. [Release baseline](../mit-scope-date-base-1/result.md) · [Candidate replies](raw.jsonl)

| Change between the two questions | Pairs | Both passed | E1 only | Release only | Both failed |
|---|---:|---:|---:|---:|---:|
| Site changed, date held fixed | 4 | 4 | 0 | 0 | 0 |
| Date changed, site held fixed | 4 | 3 | 0 | 0 | 1 |
| All cases | 8 | 7 | 0 | 0 | 1 |

Each checkpoint passed all four pairs that required changing citations while the numbers agreed. Both passed three of four pairs whose numbers differed. The release was already near the maximum on this roster. The adapter preserved its correct cases and left the single observed error. This small, exploratory test measures factual applicability with greedy decoding. It supplies no evidence of a gain on this roster and leaves transfer beyond the original development tasks open. [Frozen questions](../../application_reading/scope_date/cases.jsonl) · [Paired scores](comparison.json)

## Reproduction and compute

Rex's MIT job 31576296 completed on December 4, 2026 in 2 minutes 52 seconds on one H200, with four CPUs and 96 GB of host memory. There were no retries or commercial API charges. Eric used no compute or credits for this run. Both jobs used the same model revision, container, input file, greedy seed zero, direct-answer rendering and 96-token cap. The candidate preflight confirmed identical prompt token IDs and matching opening, stop and pad IDs. The two jobs had the same H200 GPU class and library versions on separate cluster nodes. The base driver was 620.70.06 and the E1 driver was 595.112.07. Both reported 3,264 input tokens and 320 generated tokens. [Collection plan](../mit-scope-date-base-1/e1-plan.md) · [Diagnostics](diagnostics.json)

The collector saved all 16 replies in roster order, with normal stops. The raw response file SHA-256, `c2a3bc0accc052cf12f5b7bb085978065770adc5cdf0fb9855f662078bedd0ac`, matched on MIT and locally. An independent value-and-source check against the frozen key agreed with the paired scorer. The scoring key remained local.

```sh
results=competition/role_conflict/results
python3 -m competition.role_conflict.application_reading.scope_date.compare \
    --release "$results/mit-scope-date-base-1" --candidate "$results/mit-scope-date-e1-1"
```
