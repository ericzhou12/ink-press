# Blind collection for GYM-TRANSFER-1

The [design](design.md) at cf3035fa fixes the comparison and scoring. These instructions document
collection only. The two models receive exactly the same IDs and messages. No answers were
regenerated for the preflight.

## Input check

From the checkout root, run `python -m competition.state_tracking.gym_transfer_preflight` locally.
Compare its output with [preflight.json](preflight.json). It checks the input digest, unique IDs,
question text, task tags and seed range, ten questions per task and the order of the ID hashes.
It checks for matching questions after Unicode NFC and whitespace normalization against 174 and
90 questions in the two screens and all 300 in the inventory pool. None matched. It cannot
determine semantic overlap or whether the private answers are correct.

The first 31 questions cover all twelve tasks. A partial run still lacks the registered comparison.
The key holder should verify the original roster digest and its complete projection to the blind
IDs and messages after raw collection, before grading.

## One direct worker

Only the assigned collector launches. Verify that the paired and rank jobs have ended. Recheck
the credit balance, expiry, concurrent costs, rates and payment safeguards. Require a clean pushed
revision, no existing application for this run and no `state_tracking/evals/gym-transfer-1`
directory on the volume. The directory marker rejects a subsequent launch but cannot protect
against two clients starting simultaneously.

The [worker](../../gym_transfer_modal.py) mounts the blind prompts directly. One H200 runs the
release, then checkpoint 71 in a fresh model process. The 29,000-second execution limit includes
both loads and the volume refresh. The worker reserves 120 seconds to save partial results.
At $4.99 per GPU hour, four CPUs at $0.0473 each and 64 GiB at $0.008 per GiB hour, including
420 seconds startup and two seconds idle, the planned compute costs at most $46.52. The $50
ceiling covers both arms and overhead. Recalculate with current prices before launch.

```bash
modal run --detach -m competition.state_tracking.gym_transfer_modal::collect --revision "$(git rev-parse HEAD)"
```

Record the revision and application ID. If the client exits, check the existing application.
Preserve the raw files and their hashes privately before handing off for grading. Require 120
matching replies per arm, the same prompt lengths, no request errors and a completion record.
A cutoff is an observed output. A missing reply stays missing. Do not backfill or relaunch.

## Verify the handoff before grading

Before launch on December 7, the collector gained a check for swapped downloads.
The worker saves each reply file's SHA-256 under its model name in `finished.json`.
This leaves the questions, models, generation settings and grading unchanged.

Download `inputs.jsonl`, `job.json`, `finished.json`, `release/replies.jsonl` and
`grpo/replies.jsonl` into a fresh directory, preserving those paths. Save a
`sha256.json` mapping those five relative names to their local SHA-256 digests.
From the launch revision run the offline check with the full recorded commit.

```bash
python -m competition.state_tracking.gym_transfer_audit ARCHIVE --revision FULL_LAUNCH_COMMIT
```

The check compares the files with the worker's per-model hashes and the registered
input, commands and checkpoint. It requires the same 120 IDs in order and matching
prompt lengths. A missing response field fails the check. An explicit null remains
available for the grader to handle. No answer key is needed. Preserve incomplete
evidence as collected and hold the key if verification fails.
