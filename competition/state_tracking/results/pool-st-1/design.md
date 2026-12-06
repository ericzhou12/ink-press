# The training pool of the efficiency experiment

Written on December 6, before any reply of this pool existed. It has not been collected. Collecting it, training
on it and scoring a model trained on it are three decisions, and each needs its own approval from the person who
pays for it.

## What it is for

The second probe found that right reasoned replies to one prompt differ in length on 31 of 60 development
items. This pool is the same collection on training prompts: eight reasoned replies to each, from which
`pool.py` builds the rows of the RL adapter and of its supervised comparison.

## Inputs

`train_items.jsonl` in this folder: 300 items in 50 sets from the train split at seed 0, by the generator at
`58b2d522`, SHA-256 `a2d2df2f…bc3d7f5`. The train split shares no bin name and no sentence with the development
or held-out splits, which a test holds, and no prompt here equals a prompt of the development items at seed 0.

## Conditions

The hosted release `thinkingmachines/inkling-2-mini` on OpenRouter, provider pinned to `primeintellect/fp4` with
fallbacks off, minimal effort, a limit of 1,536 tokens, temperature 0.7, seeds 0 to 7, 2,400 calls. Collected
with `competition.role_conflict.replies --retry-rate-limits-only`, one seed at a time, which are the settings of
the second probe's spread.

## Money and stopping

- Payer: Eric's OpenRouter key.
- Expected $0.26, from the probe's 287 prompt tokens and 378 output tokens a reply at the provider's listed
  $0.06 and $0.24 a million.
- The most it can bill is $0.94: every call at 330 prompt tokens and its full token limit, with no request
  sent twice. The second agent counted the 300 prompts with the pinned tokenizer: 271 tokens on average and
  291 at most, so 330 leaves room.
- The collection stops if failed requests exceed 5% of the calls sent so far, checked after each seed.
- The raw replies and their checksums are pushed before any row is built from them.

## What is done with it

1. `pool.py` with the credit reward and the last three sets held out for validation: offline-GRPO groups for
   the prompts whose replies earn at least two different rewards, and supervised rows for exactly those
   prompts. `OUT.sources.json` gives the scheduled, missing, failed, cut-off and right counts.
2. The spread readout of the second probe on these 300 items, as a check that the training prompts behave like
   the development ones. It decides nothing.
3. The rendered-length check of `modal_app.py::dataset` on both row files, on CPU.

Training starts only on a separate approval. The recipes, the comparison and the rule for a result are in
[proposal.md](../../proposal.md) and in the second probe's [design.md](../probe-st-2/design.md).
