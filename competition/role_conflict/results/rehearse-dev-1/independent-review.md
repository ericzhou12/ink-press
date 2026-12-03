# Did the one-command rehearsal reproduce earlier saved answers?

We verified all ten SHA-256 entries in the rehearsal manifest and the four original inventory and utility reply-file hashes in the two earlier run manifests. Joining by item ID and sampling seed gave the same complete roster and ordering in every comparison.

| Saved local checkpoint | Exact inventory response text | Exact ordinary-utility response text |
|---|---:|---:|
| Untrained release | 384/384 | 72/72 |
| Balanced E1 adapter | 384/384 | 72/72 |

All 912 matched rows also agree on finish reason, recorded error, reasoning content, recorded attempt count, and input and output token counts. Every rehearsal row finished normally. Time in seconds differs on all 912. The rehearsal adds the first generated token, first message kind, and malformed-turn status; the original files have no such columns. The attempt-count values are null and cannot establish retry counts. These timing and schema differences account for all differences between the original and rehearsal rows.

The counts describe the same 128 inventory prompts and 24 utility prompts at the same three seeds per checkpoint. They support test-retest agreement for these requests and provide zero additional independent cases. The two reported app costs in the manifest are the operator's estimates. This audit incurred no inference charge.

[Rehearsal manifest](manifest.json) · [Earlier release](../base-direct-64/independent-review.md) · [Earlier E1 adapter](../balanced-masked-e1/independent-review.md)
