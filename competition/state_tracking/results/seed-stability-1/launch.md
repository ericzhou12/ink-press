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
