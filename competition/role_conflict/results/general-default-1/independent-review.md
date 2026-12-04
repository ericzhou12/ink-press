# Independent review of the default-effort smoke

At commit `8f39a853`, the untrained release and the one-epoch balanced adapter both passed all 20 fixed requests. The eight tool requests per model each produced exactly one call. I checked the tool name in both the message header and its JSON, the argument keys and types, and the expected values against the four declared schemas. The harness recorded these calls without executing them. Each model also passed all three items in each utility family, including the proposed calls written as ordinary JSON text.

I independently checked the four file hashes in the manifest and matched both outputs to the input roster by item ID and seed. The 40 replies all had seed 0, a normal stop, no infrastructure error and no malformed-turn flag. All 40 recorded the message-opening token followed by a first message of kind `thinking`. The decoder supplied the opener fields. The stored files omit the full generated token sequence. None of the four warning thresholds registered in `design.md` fired.

| Fixed items | Items per model | Release passes | Adapter passes |
|---|---:|---:|---:|
| Instruction following | 3 | 3 | 3 |
| Arithmetic | 3 | 3 | 3 |
| Supplied-fact lookup | 3 | 3 | 3 |
| Tool proposal written as text | 3 | 3 | 3 |
| Structured tool call | 8 | 8 | 8 |

At temperature 0.7 and a 1,024-token limit, the release generated 2,704 tokens (135.20 per reply) and the adapter generated 1,675 (83.75 per reply). One shelf lookup used 803 tokens on the release and 58 on the adapter, accounting for 745 of the 1,029-token difference. Sixteen of the 20 responses were shorter with the adapter. These counts describe one seed on 20 development items. They cannot establish the registered retry-inclusive efficiency result, sensitivity to other seeds, end-to-end tool success or retention across a broader benchmark.

The manifest lists 574 seconds for the release app and 415 seconds for the adapter app, plus 44 seconds for CPU preflight. Its two provisional GPU billing figures total $1.31. The reply files do not contain a complete attempt ledger. Timing, hardware and billing are operator-reported.

## Timing sensitivity for the larger ordinary-task check

The table sums the saved request times, excluding app startup, model loading and other time outside the recorded requests. Each checkpoint received 5,478 input tokens across the same 20 requests at seed zero.

| Family | Paired requests | Generated tokens, release / E1 | Recorded seconds, release / E1 | E1 faster |
|---|---:|---:|---:|---:|
| Instructions | 3 | 295 / 203 | 56.19 / 41.63 | 3/3 |
| Arithmetic | 3 | 170 / 149 | 31.97 / 30.58 | 2/3 |
| Supplied-fact lookup | 3 | 1,003 / 224 | 187.05 / 44.85 | 3/3 |
| Tool proposal in text | 3 | 483 / 401 | 91.66 / 83.95 | 2/3 |
| Structured tool call | 8 | 753 / 698 | 142.05 / 142.66 | 3/8 |
| All | 20 | 2,704 / 1,675 | 508.93 / 343.67 | 13/20 |
| Excluding the one shelf lookup | 19 | 1,901 / 1,617 | 358.62 / 331.43 | 12/19 |

Recorded request time fell 32.5% overall and 7.6% after removing the shelf lookup from both sides. The median paired change was −1.54 seconds across all 20. The shelf lookup explains 138.07 of the 165.25 seconds saved. Structured tool requests generated about 7% fewer tokens with E1, while their total request time was essentially identical. The aggregate time saving depends on one request. Budget the pending [100 ordinary-task controls](../general-controls-1/design.md) without assuming that saving, and record timings by family alongside correctness. This comparison used the saved replies and incurred no new charges on either account.
