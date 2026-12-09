# SEED-STABILITY-1 collection record

MIT Engaging accepted both jobs on December 8, 2026, Eastern time.
Each was pending on priority at submission. The scheduler confirmed one H200
per job on `mit_preemptable`, three hours maximum, no requeue, deadline
December 9 at 08:00 Eastern. Both jobs use Rex's research allocation.
The dry runs numbered 32291425 and 32291428 were estimates only.

| Job | Submitted | Inputs and worker | Work |
|---|---|---|---|
| 32291469 | 18:20:42 | [Reference manifest](reference.sha256) | Release and candidate |
| 32291481 | 18:20:59 | [Replication manifest](replication.sha256) | Train at seed 3 and evaluate seeds 2 and 3 |

The [design](design.md) and executable sources were frozen in
`489ecb29b75d255764f5d92067ee85baf459c82e`. Both manifests were pushed in
`138eb228` before submission. Each matched its remote copy, including all 14
file checks. A local export reconstructed 282 training groups and 18 validation
groups with the original SHA-256 digests. The allocated workers check the
image and base model separately before loading. No job consumes another job's
output. There are no results in this record.

## Before scoring

Both jobs started at 18:25:17 Eastern on the same node. The reference and
replication pairs still ran in different jobs. A separate [seed 0 retrain](../mit-rehearse-1/)
reproduced the submitted weights byte for byte on an H200. This does not show
that retraining on other hardware gives identical weights.

Run the offline receipt check on a directory holding only the downloaded
`reference/` and `replication/` records. To check just one finished job,
append `--mode reference` or `--mode replication`. Keep the report outside
both directories. A single job cannot establish the comparison.

```bash
python -BS -m competition.state_tracking.seed_stability_audit RAW_DIRECTORY
```

The check compares the reported checkpoint digests with the archived pins.
It does not download or rehash the new weights. Preserve the raw commit before
grading. Alongside the registered interval, show token savings for each of the six
matched sets as descriptive context. Each set has six distinct programs with the
same starting counts, operation types and amounts, but different bin assignments.
This reporting choice was recorded during collection, before grading. It changes
none of the registered conditions.
