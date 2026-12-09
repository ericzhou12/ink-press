# Does shorter reasoning hold when more updates matter?

The adapter used fewer generated tokens at every tested dependency depth.
The six versions in each set all have 12 updates and share initial counts,
operation types and amounts. Bin assignments change which updates feed the
requested answer.

| Updates on the answer's dependency path | Release correct | Adapter correct | Tokens saved across all replies | Tokens saved where both were correct |
|---:|---:|---:|---:|---:|
| 1 | 30/30 | 30/30 | 37.91% | 37.91% |
| 2 | 29/30 | 29/30 | 42.37% | 40.30% |
| 4 | 29/30 | 30/30 | 45.24% | 43.78% |
| 6 | 30/30 | 30/30 | 41.02% | 41.02% |
| 8 | 29/30 | 30/30 | 41.64% | 39.92% |
| 10 | 30/30 | 30/30 | 40.17% | 40.17% |

Savings are ratios of total tokens within each row. The H200 jobs on
these questions produced identical replies, which we count once. [Paired
development evaluation](README.md).

Every model got every answer right in six new sets. Across three training
seeds and six depths, the savings range from 33.62% to 46.70%. The candidate
saved 37.92% at depth 1 and 36.01% at depth 10. The three adapters use the
same data, decoding seed and release baseline. [Training-seed replication](../seed-stability-1/README.md).

The absolute savings at depth 10 exceeded the savings at depth 1 by 19.8
tokens on average on the original questions. The 95% interval from redrawing
whole sets is −1.6 to 42.53 tokens. For the three adapters on the new questions,
the same depth contrast was −21.17, −9.67 and −42.83 tokens. The contrast is
exploratory. The samples provide evidence that shortening persisted at greater
depth within these 12-update tasks. They leave open how the adapter's savings
change with depth on new task families or longer programs.

The audit verifies the archived replies and recomputes each depth from the
program. These are measurements of saved outputs and program dependencies.

```bash
python -BS -m competition.state_tracking.route_depth |
  cmp - competition/state_tracking/results/paired-dev-1/route-depth.json
```
