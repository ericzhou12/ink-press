# Does the adapter follow the query when the target moves?

Private follow-up, December 11, frozen before inference. The original single-bin task asks about
the first listed bin on every program. Its high accuracy leaves open whether the model follows
the final question or implicitly chooses the first target. This study leaves the existing
training, development, held-out and competition records unchanged.

## Matched inputs

Use 18 fresh development programs of twelve operations on four bins. Six each have dependency
depth 2, 4 and 6. Each has two targets with distinct two-digit answers, each different from its
initial value. Both require the same positive numbers of arithmetic steps and routing steps
and have distinct sets of dependencies. The four final counts are distinct. These are selected
cases and one familiar language template.

Ask for A and B separately after the same history. Swap their positions in the starting list,
changing no values, operations or query wording, and repeat both questions. The later slot is
second, third and fourth equally often at each depth. Within each fixed ordering a solver that
only uses the first bin cannot solve the pair. A solver can track all four bins.

The generator seed is query-switch-dec11-v1. The six SHA-256 digests in panel_worker.QUERY_SWITCH
fix the prompt-only lists, sorted by content hash within each shard. Each shard contains one
program at each depth. Run the independent English checks in test_query_text.py and verify all
six input files before the run. The worker receives no key. All prompts are distinct from the
original training, validation and development data. No reserved set is used.

## Models and readout

Use Inkling 2 Mini fcd43a42, then the unmerged E-GRPO-1 checkpoint 71 with all six files
verified, on the same H200 within each shard. Halo hopper-1.3.0, default passes, minimal
effort, temperature 0.7, seed 0, 768 generated tokens, one request at a time, one attempt.
Require all 144 replies with matching prompt token counts, successful job records and
checksums before making a full comparison. Save the archive hashes before grading.
No retuning, substitutions or selective retries. If interrupted, report the missing coverage.

A correct reply ends normally with exactly the expected decimal count after trimming surrounding
whitespace. Count cutoffs and malformed replies as wrong. The primary endpoint is the number
of 36 fixed-order query pairs with both answers correct per model, with paired wins and losses.
Also report all four correct per program, individual accuracy by target position, returns of the
other target's value, identical normal answers to both questions, and cutoffs. Measure generated
tokens including failures on all 72 prompts, on the 36 later targets and on joint successes.
Use relative reductions in total length. Report descriptive 95% bootstrap intervals using
10,000 draws of whole programs within depth with seed 0, keeping both orders, queries and models
together. The 18 programs are the sampling units. Report ceiling effects explicitly.

Call this supportive of efficient query switching on this sample only if GRPO has no fewer
fully correct pairs and no fewer correct later targets than release and saves at least 20%
of generated tokens on later targets both solve. If there are no shared later successes,
report this comparison as unavailable. This criterion cannot establish accuracy equivalence
or internal state tracking. Neither result will replace a frozen benchmark.

## Run boundary

Rex owns both arms. Six calls, each capped at 2,480 seconds plus 420 seconds startup and two
seconds scaledown, with zero configured retries. One H200, four CPU cores and up to 64 GiB
per call. At the checked rates the planned compute maximum is $27.53 across the six calls.
Reserve $30 in grant credits with the owner-confirmed $0 net spend limit. No card spending,
extra funds or charges to a teammate. A committed volume marker guards against re-execution.
