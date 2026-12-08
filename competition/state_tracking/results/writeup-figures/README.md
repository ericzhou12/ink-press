# Inkling 2 Mini figure sources

Rebuild all three figures from the checkout root with Python 3.12 or 3.13 and Matplotlib
(tested with 3.10.6). Use a fresh output folder. No model, API, key or network is needed.

```sh
MPLBACKEND=Agg python -B -m competition.state_tracking.writeup_figures /tmp/inkling-figures
```

The [renderer](../../writeup_figures.py) checks eight JSON files against pinned SHA-256
digests. Values are rounded only for display. The images contain aggregate results only.

## 1 · Correct answers by generated-token threshold

![At 256 tokens, 145 of 180 GRPO attempts and 17 release attempts were correct. By the original 768-token limit the counts were 179 and 177.](budget.png)

- Source: [development budget summary](../dev-budget-frontier/summary.json), `release_comparison`.
  The [curve builder](../../budget_frontier.py) verifies the development archives and
  counts correct normal stops at every integer threshold. The renderer checks the
  eight tabulated thresholds, then matches the endpoints and mean lengths to the
  [same-job audit](../paired-dev-1/audit.json), `pooled`. These are the same replies.
- The three sampling seeds repeat the same 60 questions. A threshold is applied after
  generation. Keep the [supervised comparisons](../dev-budget-frontier/README.md)
  nearby when discussing alternative ways to achieve short answers.

## 2 · Reward assignment and response length

![Preferring shorter, shuffling and preferring longer correct replies gave mean lengths of 222, 393 and 594 tokens, with 59, 59 and 46 correct out of 60.](rewards.png)

- Source: [reward comparison](../rank-direction-1/readout.json), `arms`, `triplets`
  and `common_correct`. Each bar uses all 60 attempts. The last column uses only
  the 45 questions all three arms solved.
- This controlled comparison used training seed 2 and sampling seed 0. The submitted
  adapter in figures 1 and 3 used training seed 0. The shuffled arm reassigned rewards
  only among correct replies to the same prompt. Wrong replies kept zero reward.

## 3 · Generated tokens and correct answers by task

![GRPO used fewer tokens per reply than the release on all four rows. Correct counts for release and GRPO were 49 and 54 of 54, 95 and 95 of 100, 59 and 60 of 64, and 45 and 46 of 50. The supervised adapter, run on two rows, had 51 of 54 at 398 tokens and 98 of 100 at 419.](transfer.png)

| Row | Frozen comparison | Fields |
| --- | --- | --- |
| Inventory | [HELDOUT-1](../heldout-1/readout.json) | `common_items` → `release`, `sft`, `grpo` |
| Reasoning Gym | [GYM-TRANSFER-1](../gym-transfer-1/readout.json) and, for the supervised point, [GYM-SFT-1](../gym-sft-1/readout.json) | `primary_100` |
| CRUXEval-O | [CRUX-O-2](../crux-o-2/readout.json) | `readout.arms` → `release`, `grpo` |
| Math | [MATH-GUARD-1](../math-guard-1/readout.json) | `release.all`, `e-grpo-1.all`, with correct count from `right × graded` |

Rows have different tasks and limits. Do not pool them or infer accuracy equivalence.
Inventory excludes six unpaired questions. On Gym, three successes changed in each
direction. The [paired breakdown](../gym-transfer-1/paired-audit.md) gives the cutoffs
and normally stopped errors. The supervised adapter answered the inventory and Gym
questions only, so the other two rows say "not run". On Gym it was right on three more
questions than GRPO at 65 more tokens, and the test registered for a GRPO advantage
was missed. The shuffled-reward comparison answers a separate question and does not
enter this figure.

The transfer image was rendered on December 8 in a `python:3.12-slim` container with
Matplotlib 3.10.6. Its bytes can differ from a render on another machine.
