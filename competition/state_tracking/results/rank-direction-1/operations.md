# Running and checking the three reward assignments

Prepared before any RANK-DIRECTION-1 launch. The [design](design.md) fixes the hypotheses,
sampling schedule, analysis and interpretation. This page documents the implementation.

## Before starting

Confirm ownership and check the live credit grant, expiry, concurrent commitments, rates and
payment safeguards. Use credits only. The proposed ceiling is $62 total on Rex's workspace.
The three single-container H200 arms share 35,400 execution seconds. Each allows 420 seconds
of startup and two seconds idle. At $4.99 per GPU hour plus four CPUs at $0.0473 each and 64 GiB
at $0.008 per GiB hour, that is at most $57.97 for the planned compute. The remaining allowance
is for overhead. Recalculate before launch. Do not start if the bound cannot be covered or if
a card could be charged.

### December 7 amendment before launch

The original plan allowed 11,800 seconds per arm. Move 1,800 seconds from ordinary to reversed
while keeping the total fixed. The training recipe, seed, data, 768-token limit, 60 matched
questions per arm and requirement for all 60 complete triplets are unchanged. Differences in
the time limits must be disclosed for any incomplete run. No partial comparison qualifies.

| Arm | Hard execution limit in seconds | Approximate affordable mean length at 0.216 s/token |
|---|---:|---:|
| Ordinary | 10,000 | 588 |
| Permuted | 11,800 | 726 |
| Reversed | 13,600 | 865 before applying the 768-token limit |

This stress test uses 1,965 seconds from [the original training run](../e-grpo-1/manifest.json),
300 seconds assumed for preparation and loading, and 120 seconds reserved for saving.
Divide the remaining seconds by 60 and by the rounded ratio of total request time to generated
tokens from [the supervised comparison](../dev-eval-1/e-sft-2/replies.jsonl). That ratio includes
prompt work. Sixty 768-token replies would need about 12,338 seconds including those allowances.
Reversed rewards favor longer answers. Ordinary GRPO previously averaged 227 tokens across three
sampling seeds. The new training seed, variable throughput and unknown response lengths mean
that any arm can still time out.

## Launch

Use one clean, pushed source revision throughout. Reconstruct the inputs with the design's
builder and verify the five output hashes. Confirm the corresponding output, checkpoint and
dataset paths are absent and there is no active application for that arm. Run the direct
[worker](../../rank_modal.py) once for each of ordinary, permuted and reversed. Each function fixes the arm and
its own time limit. From the root of that checkout, use each command once after the checks.

```bash
revision=$(git rev-parse HEAD)
modal run --detach -m competition.state_tracking.rank_modal::collect_ordinary --revision "$revision"
modal run --detach -m competition.state_tracking.rank_modal::collect_permuted --revision "$revision"
modal run --detach -m competition.state_tracking.rank_modal::collect_reversed --revision "$revision"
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
