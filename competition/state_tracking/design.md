# Tracking state without writing it down

A study beside the source-selection project in `competition/role_conflict`. Nothing here has been run on a model.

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
| The asked bin's starting count | 0.05 | 0.10 | 0.03 | 0.04 | 0.03 | 0.01 |
| Only the lines that name the asked bin | 0.04 | 0.02 | 0.02 | 0.06 | 0.10 | 0.17 |
| Follow the swaps and copies back, then give that bin's starting count | 1.00 | 0.09 | 0.03 | 0.03 | 0.02 | 0.00 |
| The commonest answer of other items | 0.03 | 0.05 | 0.05 | 0.04 | 0.03 | 0.03 |

The last two rows are from 900 items, with the commonest answer taken from another 900. At depth 1 the one step
the answer depends on is the swap or copy itself, so following it back is the whole task there: depth 1 measures
redirection with no arithmetic, and the other depths measure both. The six prompts of a set have the same number
of words, since they differ only in bin names. Whether they have the same number of tokens has to be checked with
the model's tokenizer.

Train, development and held-out items share no bin name and no sentence. A test holds the table's bound, the set
structure and the split separation.

## The first experiment

One probe of the untrained release on 20 development sets (120 items), answering directly and with minimal
reasoning. It reports, by depth:

- the share right in each mode, and the output tokens;
- with 8 sampled direct answers an item, the share of items whose samples hold both a right and a wrong answer.
  An item whose samples all score alike gives offline GRPO nothing to learn from.

The study goes on only if reasoning beats direct answers by 30 points at two adjacent depths, and 30% of items
have mixed samples. `readout.py` grades the replies and applies that rule.

```bash
python -m competition.state_tracking.generator --split dev --n-sets 20 --out items.jsonl
# three collections with competition.role_conflict.replies: direct at seed 0, minimal reasoning at seed 0,
# and direct at seeds 0 to 7 for the samples
python -m competition.state_tracking.readout --items items.jsonl \
    --replies direct=direct.jsonl reasoned=reasoned.jsonl sampled=sampled.jsonl
```

## If it goes on

- Two arms on the same sampled answers: offline GRPO with correctness as the reward, and supervised training on
  the answers the machine accepts. Each is trained on the answer tokens only and must pass the thinking-opener
  gate of the first project.
- Scored on fresh items: share right by depth, and every generated token and second per right answer.
- A charge per output token in the reward is a third arm, tested apart.
- Passes: the publisher's variable-loop checkpoint at 1 to 5 passes on the same items, untrained. A statement that
  training changes what the passes add needs one checkpoint measured before and after at each number of passes.

## Limits

- One family of task, built by rule. It measures state tracking in this form and nothing wider.
- Depth counts the steps an answer depends on. Two answers of one depth can differ in how hard the arithmetic is.
- The variable-loop checkpoint and the release have different weights, so a result on one says nothing about the
  other.
