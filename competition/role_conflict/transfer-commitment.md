# Sealed passive-reading evaluation

On December 3 we committed to the following exact bytes after seeing the first masked adapter's development results and before measuring any candidate on this set. The prompt file contains only messages suitable for independent, single-request evaluation. A separate file holds the answers and grouping metadata. The fixture author keeps both files outside the shared repository until the training and model-selection decisions are frozen.

| File | SHA-256 |
|---|---|
| Exact inputs, JSONL | `73071a490a94eaca35d74696277eee14d373c0bc146aa5ec1fac89677599addf` |
| Answer key, JSONL | `313bdd54f6ce133538c5a71482a10f4297f54b4ebbd92c6593c72caf9d439188` |

The 384 inputs cover 64 distinct records. Each record has two possible selections tested in three ways: a single-source question, a selected-source-first request, and a background-source-first request. Thirty-two records require the answer to change when the selection changes, and 32 have agreeing answers. Record order and the identity of the selected source were balanced. There are two independently authored wording families across four settings. These controls assess passive reading in a bounded synthetic distribution. Prior exposure to all individual words or constructions cannot be ruled out.

**Readout, fixed before release.** Report strict joint accuracy separately for each request style and agreement stratum (32 pairs per cell per seed). Both members must return the exact expected value after trimming surrounding whitespace, with normal completion. Record missing replies, transport failures and missing completion status separately; keep all planned denominators visible and withhold a complete comparison if any required pair is missing. Compare the frozen adapter and release on identical prompts, pinned local stack, decoding configuration and seed. The key transfer diagnostic is the background-first, switch-required cell. Also report the within-record difference between selected-first and background-first joint success. Preserve all six cells, including the single-source anchor, regardless of their direction.

Use seed 0 as the required paired readout. Report additional pre-agreed seeds separately as sensitivity checks. If reporting intervals for an individual cell or a comparison between request styles, resample whole records within the agreement stratum, carrying all paired conditions together. Use the project's 10,000 draws and seed 17; the 32 records per stratum are the replication units. A complete single-seed evaluation would require 384 replies per model. Measurement needs its own resource agreement.

Before unsealing, record the final candidate and release revisions, decoding settings, frozen grader and seed list in the private repository. Verify both hashes against the revealed files, then evaluate both models independently. This is a new transfer test authored in response to a development failure and complements the separately registered primary evaluation.

**Implementation and sign convention.** For each checkpoint within each stratum, subtract background-first joint accuracy from selected-first joint accuracy on the same records. A positive difference is the observed penalty for placing background first. The between-model contrast within a cell is candidate minus reference. Use separate seed-level tables and fixed record-ID order for the paired bootstrap. Missing either sibling makes the whole pair unavailable, including when the other sibling is an observed failure. A present, length-capped answer counts as incorrect.

After the freeze, `python -m competition.role_conflict.sealed_inputs --inputs INPUTS` verifies the committed inputs and emits collector JSONL containing only the original messages and content-derived item IDs. Keep the key exclusively on the scoring side. To compare previously collected answers:

```sh
python -m competition.role_conflict.sealed_transfer \
  --inputs INPUTS --answers KEY --reference RELEASE_REPLIES --candidate ADAPTER_REPLIES \
  --reference-label RELEASE_REVISION_AND_SETTINGS --candidate-label ADAPTER_REVISION_AND_SETTINGS
```
