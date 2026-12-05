# Tracking state without writing it down

A study beside the source-selection project in `competition/role_conflict`. One probe of the untrained release
has run, and nothing has been trained. [proposal.md](proposal.md) holds the probe's numbers, the benchmark built on
them and the plan.

## The question

Inkling 2 Mini runs its middle layers three times for every token. Its publisher reports that more passes let it
follow longer chains with no written reasoning. We ask whether offline RL against a reward a program can check
makes the model's direct answers track state further, and how that depends on the number of passes.

## The task

Four named bins hold whole units. Twelve numbered steps change them: add, remove, double, move, copy and swap.
The user asks how many units one bin holds at the end, and the reply is one two-digit number. `machine.run` gives
the right answer. No text from a model and no Python from an item is ever executed.

What varies is the **depth**: how many of the twelve steps the answer depends on, its dependency steps
(`machine.depends_on`). On this machine those steps form one chain, since each passes on a single count. Items
come in sets of six, at depths 1, 2, 4, 6, 8 and 10. The six share their starting counts, their twelve operations
and amounts in order, the asked bin and the length of the answer. They differ only in which bins the steps name.
So a set separates how much must be computed from how much must be read.

Every answer depends on at least one swap or copy. Without that rule, applying only the lines that name the
asked bin was right on 60% of depth-1 items. With it, on 1,800 development items:

| Lazy reading | 1 | 2 | 4 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|
| The asked bin's starting count | 0.03 | 0.11 | 0.04 | 0.03 | 0.03 | 0.03 |
| Only the lines that name the asked bin | 0.01 | 0.06 | 0.07 | 0.05 | 0.08 | 0.06 |
| Follow the swaps and copies back, then give that bin's starting count | 1.00 | 0.18 | 0.03 | 0.05 | 0.02 | 0.02 |
| The commonest answer of other items | 0.04 | 0.05 | 0.04 | 0.01 | 0.03 | 0.02 |

The last two rows are from 900 items, with the commonest answer taken from another 900. At depth 1 the one step
the answer depends on is the swap or copy itself, so following it back is the whole task there: depth 1 measures
redirection with no arithmetic, and the other depths measure both. The six prompts of a set have the same number
of words, since they differ only in bin names. Their token counts are close and not always equal: by the hosted
endpoint's count, 37 of the probe's 50 sets had six prompts of one length, and the widest spread in a set was 9
tokens of about 287.

A larger item has a list that is a multiple of twelve steps, over up to twelve bins, and its six depths grow in
proportion: a 48-step list has depths 4, 8, 16, 24, 32 and 40. The generator picks the steps an answer depends
on and then names bins to fit, so any size is built at once.

Train, development and held-out items share no bin name and no sentence. A test holds the table's bound, the set
structure and the split separation.

## The first probe

The untrained release answered 50 development sets (300 items) directly, 8 samples an item, and once with minimal
reasoning. `readout.py` grades the replies and applies a rule set before the run: the study of direct answers to
these items goes on only if reasoning beats direct answers by 30 points at two adjacent depths, and 30% of items
have samples holding both a right and a wrong answer. An item whose samples all score alike gives offline GRPO
nothing to learn from.

```bash
python -m competition.state_tracking.generator --split dev --n-sets 50 --out items.jsonl
# three collections with competition.role_conflict.replies: direct at seed 0, minimal reasoning at seed 0,
# and direct at seeds 0 to 7 for the samples
python -m competition.state_tracking.readout --items items.jsonl \
    --replies direct=direct.jsonl reasoned=reasoned.jsonl sampled=sampled.jsonl
```

The probe's items are stored with its replies in `results/probe-st-1`. The generator has changed since they were
drawn, so the same seed now gives other items.

The first half of the rule held at every depth, by 84 to 100 points. The second did not: 52 of 300 items were
mixed, 17.3%, with an interval over sets of 13.7% to 21.3%. So offline GRPO on direct answers to twelve-step lists
is dropped, and the proposal trains on shorter lists and on reasoned answers.

## Limits

- One family of task, built by rule. It measures state tracking in this form and nothing wider.
- Depth counts the steps an answer depends on. Two answers of one depth can differ in how hard the arithmetic is.
- The variable-loop checkpoint and the release have different weights, so a result on one says nothing about the
  other.
