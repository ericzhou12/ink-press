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
