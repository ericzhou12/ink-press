# Optional local export check

This is a plan, with no merged result yet. The submitted evaluation uses an unmerged adapter.
The question here is whether a local bf16 export changes any of six known replies. Loading
a directory in Halo does not test a serving engine.

Only consider this after the separately authorized public adapter rehearsal finishes and
its paired outputs are preserved. Stay inside that allocation. Skip if the rehearsal fails,
if this could delay another task, or if less than 35 minutes remain. Check the allocated
device, host memory and scratch quota as well as filesystem free space. Allow at least
80 GiB of free scratch and 100 GiB free on the H200. A named Hub base skips the merge
tool's local size check. Do not use the default CPU placement or the streaming conversion.

The six original files must pass the [adapter check](rehearsal_audit.py). Keep the original
adapter and base read-only. The adapter configuration pins the recipe's base revision.
Its 120 pairs of rank-16 matrices target five attention projections in each of 24 layers.
Halo's [Mini description](../../agent-docs/models/inkling2.md#inkling-2-mini) describes
the full load that dequantizes the experts before a bf16 save.

Use the same pinned offline cache and Halo image. Record the input and output hashes,
merge log and exit status. Use a fresh, absolute scratch path for the standalone model and
a separate new directory for the merged evaluation. Check the export has the expected
loop configuration and no remaining packed quantization config. Reject a top-level
`adapter_config.json` or adapter weights at the model root. Halo's
[full merge](../../halo/checkpoint/tools/adapter_merge.py) deliberately records the
original PEFT configuration under
[`original_adapter_config/`](../../halo/checkpoint/format.py). Preserve that nested
provenance file when checking the output. A recursive ban on `adapter_config.json`
would incorrectly reject this export.
Evaluate once with the same six development items, item and sampling seeds zero,
temperature 0.7, minimal effort, and the same 768-token cap. Pass the merged directory
as the model, with no adapter, and verify the roster hash before inference. No retries,
tuning or replacement of the original results.

After preserving the raw replies, compare them offline. The final argument must match
the model path used on the worker, even if the reports have since been copied elsewhere.

```bash
python -BS -m competition.state_tracking.export_replay SMOKE_ROOT MERGED_EVAL ABSOLUTE_MODEL_PATH
```

Report the full six pairs, including changes in final text, reasoning, correctness, stop
reason and token counts. A change in prompt token counts blocks comparison. Equal counts
alone cannot prove identical token IDs. Equality on six questions cannot establish general
equivalence. Differences may follow from rounding and stochastic decoding. The audit
checks the reports and replies, and cannot certify which weights were loaded.
