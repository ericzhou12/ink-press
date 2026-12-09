# How often does Inkling solve every version of a problem?

One GRPO run rewarded shorter correct answers. A second shuffled the same
rewards among correct answers. Both got **59 of 60** right. Group the questions by the
problem they came from and ask how much room every correct answer needed.
The model trained to favor short answers finished nine full sets within
313 tokens per reply. The model trained with shuffled rewards needed
372 tokens for its first full set and 687 to finish nine.

We checked the saved replies from [RANK-DIRECTION-1](../rank-direction-1/README.md) retrospectively.
We trained at seed 2 for 71 updates on the same eight responses to each of
282 prompts. We kept the reward values for each prompt and changed which
correct response received each value. We used one fixed shuffle. All models
had 768 tokens at evaluation. Lower thresholds count which saved replies had
already finished. Changing the actual generation limit could change the replies.

## Six assignments per problem

A set keeps the initial counts, question, twelve operation types, amounts
and wording fixed. Only the bins named in the updates change. The answer
depends on 1, 2, 4, 6, 8 or 10 steps across the six variants. A set counts
only if **every** reply stopped normally with exactly the expected number
within the threshold. One error, cutoff or longer reply loses the set.

Each cell counts sets out of ten. All rows here use sampling seed 0. The
last column averages the lowest efficiency credit in each set. Equivalently,
it averages the fraction of complete sets over all integer thresholds from
0 through 767. This gives a comparison independent of the displayed cut points.

| Training | 128 | 192 | 256 | 320 | 384 | 512 | 640 | 768 | Mean minimum credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO, short rewarded | 0 | 1 | 4 | 9 | 9 | 9 | 9 | 9 | 0.60456 |
| GRPO, shuffled | 0 | 0 | 0 | 0 | 2 | 6 | 7 | 9 | 0.33346 |
| GRPO, long rewarded | 0 | 0 | 0 | 0 | 0 | 1 | 4 | 5 | 0.11797 |
| Original release | 0 | 0 | 1 | 1 | 1 | 6 | 7 | 8 | 0.31797 |
| GRPO candidate, seed 0 | 0 | 1 | 5 | 9 | 9 | 9 | 9 | 9 | 0.60326 |
| SFT, best sampled reply | 0 | 0 | 1 | 3 | 4 | 9 | 10 | 10 | 0.48190 |
| SFT, simulator after every step | 6 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 0.67643 |
| SFT, simulator every second step | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0.17617 |

The first three rows isolate reward assignment within the
[registered training comparison](../rank-direction-1/design.md). Eight sets
were correct for both short and shuffled. Each missed a different set.
On those eight shared sets the largest maximum for the short-reward model
was still below the smallest maximum for the shuffled model.

The remaining rows come from the [original development study](../dev-eval-1/design.md).
Supervision on program-written traces after every step wins on mean minimum
credit. Supervision on selected model replies finishes all ten sets given
enough room. At 320 tokens, the seed-0 GRPO model finishes nine sets, one more
than the strongest supervised result at that threshold.

## Require the result on all three sampling seeds

For the original release and candidate we have three draws per question.
Here a set needs **18 of 18** correct replies within the threshold. The same
seed-0 answers appear above. The repeated job reproduced all 360 outputs
and counts once.

| Model | 128 | 192 | 256 | 320 | 384 | 512 | 640 | 768 | Mean minimum credit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original release | 0 | 0 | 0 | 1 | 1 | 4 | 7 | 7 | 0.26289 |
| GRPO candidate | 0 | 1 | 2 | 8 | 9 | 9 | 9 | 9 | 0.57669 |

At 768, three release cutoffs cost three sets. One normally stopped GRPO
mistake cost a different set. The candidate used a lower maximum on each
of the six sets both finished correctly. The clearest change is efficiency.
Ten development sets give little evidence about an accuracy difference.

## What does this test rule out?

Mask the bin names in the twelve updates, leaving the start and question
intact. Group identical inputs and give each group its most frequent correct
answer in hindsight. A deterministic rule using only those inputs can get at
most **15/60** correct. Also give it the original prompt token count and
the ceiling rises to **27/60**. With each name's frequency in the updates
as well, the ceiling rises to **59/60**. These are lookup bounds using known
labels. They exclude row IDs and ordering and say nothing about performance
on new questions.

Only one pair matches on all those features. In set 9, the four-step and
eight-step variants both have 293 prompt tokens and mention Birch three times,
Cobalt and Fjord four times each and Garnet eight times. The answers are 18
and 32. Both the release and candidate got both right on every draw. They
distinguish at least this pair, but the assignments change in several places.
To isolate sensitivity to order, a fresh test could exchange two whole updates
while matching the dependency count, with both answer-changing and
answer-preserving exchanges.

## Reproduce from the archived development replies

Run from the repository root with Python 3.12 or 3.13. No model, network
or external packages are required.

```sh
python -BS -m competition.state_tracking.assignment_sets
```

The [analysis](../../assignment_sets.py) checks the training comparison,
both job layouts and the original prompts. It prints all ten maxima for each
row. A missing maximum means at least one answer failed. The
[tests](../../test_assignment_sets.py) also count sets directly and recover
the input classes from the underlying programs.
