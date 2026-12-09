# How much does the length change when Inkling answers again?

On the first development question the release used 330, 399 and 349 generated
tokens. The GRPO adapter used 226, 229 and 232. All six replies were correct.
The longest reply exceeded the shortest by 21% for the release and 3% for
GRPO. Across the 60 questions, the median fell from **26.3% to 10.1%**.

This exploratory comparison reuses [PAIRED-DEV-1](README.md). It asks about
variation across three sampling seeds at fixed weights. The [training-seed
check](../seed-stability-1/README.md) asks a different question.

## Require three correct answers

For each question, divide the range by the smallest observation. Scaling all
three lengths by the same factor leaves this number unchanged. At a tolerance
of 20%, count the question if the longest reply uses at most 1.2 times the
tokens of the shortest and all three are correct. A wrong answer or cutoff
disqualifies the question for that model at every tolerance.

| Allowed variation | Original | GRPO |
|---|---:|---:|
| 5% | 1 | 14 |
| 10% | 4 | 29 |
| 20% | 21 | 50 |
| 30% | 35 | 53 |
| 50% | 50 | 58 |
| Unrestricted | 57 | 59 |

Every row has the same denominator of 60. We picked these examples after
collection. Across **every** tolerance, GRPO met the requirement on at least
as many questions. Sort the eligible spreads for each model. For every rank
the release reached, GRPO reached it at a smaller or equal spread. The same
ordering held for all three choices of two sampling seeds in place of three.

Even on the 56 questions with all six answers correct, the counts at 20%
were 21 and 49. The median relative range fell from 25.3% to 10.0%.
This subset excludes both models' misses, so the three cutoffs cannot
explain the full difference.

## What went the other way?

All 60 questions contribute to the median at the top, including mistakes.
The median absolute range fell from 88 to 22.5 tokens. The relative range
narrowed on 50 questions and **widened on ten**. For example, on
`dev-bins-0009::depth-8` all six answers were right. The original used
362, 385 and 313 tokens, GRPO 309, 239 and 193. Even the longest GRPO
reply was shorter than the shortest original, yet its spread grew from
23% to 60%. Set 9 was the only set where the mean relative range grew.

Leaving out any one or two of the ten sets preserved the ordering at every
tolerance. Two of 120 ways of leaving out three broke it. Remove sets
0, 5 and 8 or 5, 6 and 8. At 55%, the original passes on 41 of the remaining
42 questions and GRPO on 40. These are sensitivity checks on related questions.

## Did request time vary less too?

On one H200, the median gap between the slowest and fastest of three requests
fell from 14.94 to 4.12 seconds. The median relative gap fell from 24.7% to
11.2%. At 20% tolerance, 22 versus 46 questions passed with all three answers
correct. In the earlier separate jobs the counts were 23 and 41. The three-draw
ordering held at every tolerance in both layouts. Restricting to two draws broke
it for seeds 0 and 1 in the paired job and seeds 0 and 2 in the earlier jobs.

The two layouts generated the same replies. We count each reply once.
[Timing](request-time.md) includes prompt processing and uses a fixed model order.
Only the original and the candidate have three draws here. These data cannot
isolate the role of the reward in reducing variation or predict a future
request's length, batching performance or the consistency of the reasoning.

## Offline reproduction

Run `python -BS -m competition.state_tracking.repeat_spread` from the checkout root.
The [analysis](../../repeat_spread.py) verifies both archives before comparison.
The [tests](../../test_repeat_spread.py) separately count successes at each
observed boundary and check all 175 ways to omit one through three sets.
