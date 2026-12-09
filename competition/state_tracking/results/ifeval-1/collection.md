# What the independent grader receives

December 9, before either panel finished and before the team opened the model answers.
The two jobs were already collecting. This note records the agreed change to storage and
handoff. It leaves the original designs in place.

| Panel on Rex's Modal grant | Start, UTC | Collector revision | Reserved ceiling |
|---|---|---|---:|
| [IFEVAL-1](design.md) | 06:39 | `3767e4432e2d0c8268b9de2754192256badfc1e9` | $45 |
| [TWO-SOURCES-1](../two-sources-1/design.md) | 07:33 | `5818d59b7818633bb6175783aeab14f9c34b20d7` | $26 |

Each job uses one H200 with no configured retry. The reservations allow for overhead.
The $36 in the IFEval design is an estimate from earlier metering. Report observed
usage separately.

## Change from the IFEval plan

The IFEval design says the team would push raw replies before grading. Instead, we retain
the original files privately outside Git and commit their SHA-256 digests plus the exact
final answers and grading metadata before grading. We use the same procedure for both
panels. This keeps generated reasoning and parser diagnostics out of the repository.
A reader with the grading copy can reproduce scores with the pinned inputs and grader.
Checking the extraction against the originals requires access to those private originals.

The [receipt tool](../../panel_receipt.py) checks the registered inputs, settings, worker
checksums, request order, lengths, timing and completeness. The grading copy contains only
the item ID, seed, response, finish reason, generated and prompt token counts, error field
and a Boolean malformed flag. It preserves whitespace and null responses. A flagged row
requires private review. Do not edit answers or drop a row to clear a flag.

First use `--grader` with a new directory outside Git. After review, check the actual
staged files with `--verify-grader`. Both commands must give the same receipt.

```sh
python -BS -m competition.state_tracking.panel_receipt PANEL ARCHIVE REVISION --grader NEW_DIRECTORY
python -BS -m competition.state_tracking.panel_receipt PANEL ARCHIVE REVISION --verify-grader STAGED_DIRECTORY
```

The [tests](../../test_panel_worker.py) compare the complete reports from synthetic raw
and projected replies, including all ten program omissions for the two-source comparison.
The IFEval projection test uses a stand-in checker. Its purpose is to check preserved fields.
The [separate language check](language-check.md) addresses checker randomness.

## Interruption

After confirming the app has stopped, preserve any incomplete archive privately. Use
`--incomplete` in place of the export flag to record digests and ordered record counts.
The receipt distinguishes worker checksums from local retrieval hashes alone. Any final
line missing its newline is hashed as received and its byte count reported separately.
No repair, retry, paired subset, grading export or score is allowed for an incomplete job.

## Completed collection

The IFEval app stopped at 12:28:43 UTC on December 9. The worker took
20,907.33 seconds to collect 80 replies per model. Both arms completed
within their allowances. The [receipt](receipt.json) and grading copies for
the [release](grader/release.jsonl) and [adapter](grader/grpo.jsonl) were
pushed at `78a06daf` before grading. The originals remain private outside Git.

Both models received all 80 registered requests in order with identical
prompt token counts. The worker's terminal checksums matched, no failed
requests were recorded and the final fields matched a second extraction
byte for byte. The review scan flagged no rows. We checked the files on
the private branch against the local copies before handing off the panel.
The [platform ledger](../platform-evidence/README.md) records the cost.
This record makes no claim about how many instructions the models followed.
