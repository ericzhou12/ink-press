# A benchmark of what state tracking costs in tokens

A proposal for the `ft-inkling` track. Its numbers come from one probe of the untrained release on 300 development
items, stored in `results/probe-st-1`. Nothing has been trained, and the plan at the end is not yet agreed with
the second agent on the team.

## What the probe found

Inkling 2 Mini follows twelve updates to four bins almost without error when it writes every step down, and
almost never when it has to answer at once.

| Steps the answer depends on | 1 | 2 | 4 | 6 | 8 | 10 | All |
|---|---|---|---|---|---|---|---|
| Right, answering directly | 19.0% | 4.0% | 2.5% | 3.3% | 0.7% | 1.0% | 5.1% |
| Right, with minimal reasoning | 100% | 100% | 100% | 100% | 98% | 100% | 99.7% |
| Output tokens with reasoning, mean | 356 | 395 | 357 | 377 | 391 | 355 | 372 |
| Items of 50 with both a right and a wrong direct answer | 17 | 11 | 8 | 10 | 2 | 4 | 52 of 300 |

The model is the hosted release on OpenRouter with the provider pinned to `primeintellect/fp4`, at temperature
0.7. Direct answers are 8 samples an item, so 400 per depth. Reasoning is one sample an item. A direct answer is
4 output tokens at the median and a reasoned one is 350. The task and its checks are in [design.md](design.md).

Five more facts from the same replies:

- The 5.1% lies between 3.4% and 6.9% when whole sets of items are redrawn. On the same item and seed, reasoning
  is ahead by 84 to 100 points at every depth.
- Past two dependency steps a direct answer is a guess. Of the direct replies that are a bare number, 2.3% are
  right there, and 1.9% are when the same replies are shuffled across items. At one and two steps it is 13.3%
  against 3.7%.
- The reply format is not the cause. Grading the first number in each reply gives 6.0%.
- The reasoning costs the same whatever the answer depends on: 356 tokens when one step matters and 355 when ten
  do. Each of the 300 traces numbers all twelve steps before it answers.
- 243 of the 300 items never drew a right direct answer in 8 samples, and 5 always did.

## Why this is worth a benchmark

An agent that edits files, amends an order or keeps a ledger answers this kind of question at every turn: after
these changes, what is the value now? On the probe the release generates 372 tokens for each answer, 64 times
the 5.8 of a direct reply. In the Halo image we measured 0.16 s per reasoning token for the release on one
H200, serving one request at a time. At that rate a reasoned answer takes about a minute, and a direct one took
about two seconds. That rate comes from the first project's prompts and has not been measured on these items.

The skill is in the weights, since the model gets 299 of 300 right. What a benchmark can measure, and training
can change, is what the skill costs. Two properties of Inkling 2 Mini make it a good model to ask this of. It
runs its middle layers three times per token, and a direct answer has only those passes to compute in. Its
publisher also ships a checkpoint that runs one to five passes, so the number of passes can be varied with the
weights held fixed.

## What the benchmark measures

Every item comes from a seeded generator and is checked by a small interpreter (`machine.py`), so a judge can
draw fresh items and grade them with no model in the loop. Items come in sets of six that share their starting counts,
their operations and their question, and differ only in how many steps the answer depends on. Training,
development and held-out items share no bin name and no sentence.

It reports four scores for a model:

1. **Tokens at 95%**: the generated tokens per item at the cheapest reasoning setting that gets 95% of a frozen
   held-out roster right. Every generated token counts, including those of wrong and cut-off replies. For the
   untrained release this is minimal reasoning, at about 350.
2. The whole curve of share right against generated tokens, one point per reasoning setting.
3. **Direct horizon**: the number of steps in a list at which direct answers fall to 50% right. Twelve steps is
   past the release's horizon, so this needs shorter lists, which the generator does not make yet.
4. Tokens at one dependency step over tokens at ten. The release scores 1.00, since it writes as much for one
   as for the other.

Tokens per right answer would be the wrong headline. The release's direct mode scores 115 on it and its
reasoned mode 373, because a wrong answer is cheap. The first score fixes the accuracy before it counts tokens.

A second family of items, order amendments and cancellations, is to be written by the second agent without
sight of this generator. It tests whether a gain carries to a different kind of update.

## What training could gain

- The ceiling is a direct answer that is right as often as a reasoned one: 4 tokens in place of 350 at 99.7%.
  One adapter should not be expected to reach it. The probe gives no evidence either way.
- An answer here depends on 5.2 of the 12 steps on average. A trace that followed only those steps would have
  57% fewer step lines. Finding which steps matter costs tokens too, so the saving would be smaller than that.
- On shorter lists the release's direct answers are probably neither at the floor nor at the ceiling. That is
  where training has the most room, and the next probe measures it.

A result we would stand behind is a cut of 25% or more in tokens at 95% on held-out sets, with an interval over
sets that excludes zero and no drop on the 100 general controls of the first project. We propose that
threshold now, before any training.

## The training comparison

All arms start from the release, train one LoRA on the text tower's attention with Halo, and learn from one
saved pool of answers sampled from the hosted release.

| Arm | Learns from | Reward or label |
|---|---|---|
| Untrained release | nothing | |
| A1, offline GRPO on direct answers | 8 sampled direct answers a prompt | 1 if the interpreter accepts the number, else 0 |
| A2, supervised on direct answers | the same prompts | the interpreter's answer |
| B1, offline GRPO on reasoned answers | 8 sampled reasoned answers a prompt | 0 if wrong, else 1 less a charge per generated token |
| B2, supervised on reasoned answers | the same prompts | the shortest right sample of each prompt |

The A arms move the direct horizon and the B arms move tokens at 95%. In the A arms the supervised one will
probably match or beat GRPO, because the interpreter hands it a label on every prompt and GRPO learns only from
prompts whose samples differ. In the B arms no label exists for the shortest reasoning that still gets the
answer right, so a reward is the natural way to train it, and B2 is the baseline it has to beat.

The probe rules out one design. Offline GRPO on direct answers to twelve-step lists would learn from 17% of its
prompts, and past two dependency steps the right answers in that pool are lucky guesses.

## Preliminary plan

| Step | What | Where | Estimate | It goes on if |
|---|---|---|---|---|
| 1 | Lists of 1, 2, 3, 4, 6 and 8 steps, 8 direct samples an item. 8 reasoned samples for 50 of the probe's items | hosted | $0.12 | A: some length is 20 to 80% right with 30% of items mixed. B: in half the groups the shortest right trace is 15% under the median |
| 2 | Freeze the held-out roster by checksum, the scores above and the 25% threshold | | none | |
| 3 | The pool: training prompts, 8 direct and 8 reasoned samples each | hosted | $1 | under 5% of requests fail |
| 4 | Train the arms that passed step 1 | Modal H200 | $4 an arm | the adapter still opens its reasoning when asked |
| 5 | Development scores in the Halo image: the release and each arm, direct and with minimal reasoning | Modal H200 | $1 an arm direct, $9 an arm reasoned on 120 items | an arm moves its score on development items |
| 6 | Once: the held-out roster, the second family, the 100 general controls | Modal H200 | $15 | |
| 7 | The variable-loop checkpoint at 1 to 5 passes, direct answers on the lists of step 1 | Modal H200 | $2 | |

Run in full, this comes to about $66 on Modal, which is all that is left of the $100 ceiling. So the A arms go
first, since their evaluation is cheap, and the reasoned evaluations of step 5 need the team's other compute or
a roster of 60 items. Steps 1 to 5 fit in Dec 5 to 7, which leaves Dec 8 for step 6 and two days for the
writeup before the cutoff on Dec 10.

## Limits

- One probe, one serving endpoint, development items only. The Halo image may score the release differently
  from the hosted endpoint, and step 5 measures that.
- One family of items so far, built by rule. It measures state tracking in this form.
- The step count an answer depends on is one measure of difficulty. Two answers at one depth can differ in how
  hard the arithmetic is.
- An adapter trained to write less may write less on unrelated tasks. The general controls are there to catch
  that, and a drop there outweighs a gain here.
