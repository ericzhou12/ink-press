# Running and checking the three reward assignments

Prepared before any RANK-DIRECTION-1 launch. The [design](design.md) fixes the hypotheses,
sampling schedule, analysis and interpretation. This page documents the implementation.

## Before starting

Confirm ownership and check the live credit grant, expiry, concurrent commitments, rates and
payment safeguards. Use credits only. The proposed ceiling is $62 total on Rex's workspace.
The three single-container H200 arms each allow 11,800 seconds of execution, 420 seconds of
startup and two seconds idle. At $4.99 per GPU hour plus four CPUs at $0.0473 each and 64 GiB
at $0.008 per GiB hour, that is at most $57.97 for the planned compute. The remaining allowance
is for overhead. Recalculate before launch. Do not start if the bound cannot be covered or if
a card could be charged.

Use one clean, pushed source revision throughout. Reconstruct the inputs with the design's
builder and verify the five output hashes. Confirm the corresponding output, checkpoint and
dataset paths are absent and there is no active application for that arm. Run the direct
[worker](../../rank_modal.py) once for each of ordinary, permuted and reversed. Here is the
ordinary arm from the root of that checkout.

```bash
modal run --detach -m competition.state_tracking.rank_modal::collect --arm ordinary --revision "$(git rev-parse HEAD)"
```

Keep the application ID and launch revision. The volume marker rejects a later replay. It
cannot prevent simultaneous launches from independent clients with stale volume snapshots.
Use a single launcher. If the connection drops, inspect the existing application before taking
any action. No automatic retries or replacement replies. The first evaluation request follows
verification of the final 71-step checkpoint. The worker reserves two minutes at the end of
collection to preserve partial files.

## Evidence and analysis

Copy the three volume directories under `state_tracking/evals/rank-direction-1-{arm}` to
one private archive root, retaining the directory names. Preserve the sanitized logs, meter
and all raw files. Check the three recorded checkpoint file hashes per arm against the files on
the volume. Save a flat `sha256.json` mapping each relative file path to its SHA-256 hex digest.
Push the raw records and hashes privately before inspecting outcomes. A run without three
complete sets of replies must be reported as incomplete.

```bash
python -m competition.state_tracking.rank_readout ARCHIVE_DIR --revision FULL_LAUNCH_COMMIT
```

The [readout](../../rank_readout.py) verifies the archived records, input and validation hashes,
prompt projection, evaluation arguments, seed and timing information before it grades. It reads
checkpoint digests from the worker records. Checking the actual remote checkpoint bytes is a
separate step. For each difference the first named arm is the one being assessed relative to
the second. Negative token differences mean shorter replies. The successful-answer comparison
uses the same subset across all three arms. Its ordering is undefined if the subset is empty.
