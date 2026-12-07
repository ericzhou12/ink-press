# When two updates share one line

In the [development run](../dev-eval-1/design.md), two supervised Inkling adapters
learned from the same programs. C1 was taught to write changed bin counts after
each operation. C2 was taught to combine two operations per line. Both saw 12
operations per question. This exploratory December 7 analysis uses the original
seed-zero replies. No model was run or chosen for this check.

## The first two operations

An opening pair is linked if operation two reads a bin written by operation one.
A copy reads its source and writes its destination. We reconstruct all four counts
from the first two C1 lines or the first C2 line, retaining unmentioned counts.
Looking at the opening pair avoids inheriting errors from earlier pairs.

| Supervised adapter | Wrong state on linked pairs | Wrong state on independent pairs | Correct final answers |
|---|---:|---:|---:|
| C1, every step | 0/33 | 0/27 | 58/60 |
| C2, every second step | 11/33 | 1/27 | 37/60 |

All ten question sets had both types of opening pair. Within each set the starting
counts, operation types and amounts are fixed. The C2 error rate on linked pairs
was higher in eight sets, tied in one and lower in one. Bin assignments and later
dependencies vary. These are ten related sets at one sampling seed. This comparison
does not isolate the causal effect of spacing or writing.

Could operation two simply have used the old state? We computed its outputs on
the initial counts and kept the first operation's changes to other bins. This
prediction differed from the correct state in 32 of the 33 linked cases. **None
of the 11 wrong opening states matched that full prediction.** Partial matches
and multiple simultaneous errors are possible.

## A correct final answer can hide an incorrect written state

All six even-numbered states matched the interpreter on 55/60 C1 replies
and 10/60 C2 replies. Among the 37 correct C2 answers, 27 had at least one
incorrect written state. A discrepancy can be on an irrelevant bin or corrected
later. A C1 cutoff repeated lines after step 12. We use the first sequence and
retain the original incorrect final grade. These checks concern recorded values
only. They do not reveal the model's internal computation.

## Which errors matter for the answer?

Starting at each even written state, we executed the remaining operations exactly
and checked the queried count. To avoid reading the answer straight from the
last line, the main diagnostic stops at step 10.

| C2 outcome | At least one state at steps 2, 4, 6, 8 or 10 would change the answer | None would |
|---|---:|---:|
| Correct final answer | 1 | 36 |
| Incorrect final answer | 20 | 3 |

Including step 12 raises the second row's first count to 23. Of the 27 correct
answers with a written discrepancy, **26 still implied the right queried count
at every checkpoint**. A later copy may overwrite a wrong value, for example.
The remaining reply had an incorrect queried count even on line 12 and gave
the right final answer anyway.

The arithmetic check carries negative values through the remaining operations
so an impossible count elsewhere cannot hide an error on the queried bin.
Three of those 26 replies and one of the 23 misses had a negative count in a
written state or during replay. These are invalid inventory trajectories even
when the queried count survives. The diagnostic does not award them extra credit.

This suggests measuring whether compression preserves values needed for the
answer alongside full-state fidelity. It cannot tell us whether the model
deliberately ignored irrelevant values. These are supervised development traces,
and the GRPO model was free to write in other formats.

## Implication for RL

Zhang and Ren's [WhiteMatter](https://arxiv.org/abs/2608.18486v2), sections 3.3
and 4.3, motivated the question of when a later operation can use a recent
update. Their method changes cross-layer attention and the prefill schedule
of a pretrained-from-scratch decoder. Our comparison concerns written updates
from two supervised adapters. It gives no evidence that Inkling implements their
mechanism or that GRPO learned an adaptive schedule.

A clean follow-up would move a dependent pair across a two-step writing boundary
by interleaving an unrelated operation. Balance early and late positions, keep the
operation streams, answer, prompt length and dependency depth fixed, and use
matched sampling seeds. Compare final accuracy and generated tokens for the
release, GRPO, C1 and C2. Keep written-state scoring separate for the formats
we can parse. This proposal is prospective and has no results.

Reproduce the counts, including all ten sets, using the [offline analysis](../../checkpoint_spacing.py).

```bash
python -m competition.state_tracking.checkpoint_spacing
```
