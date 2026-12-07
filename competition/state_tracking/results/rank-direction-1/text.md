# Most of the token saving was inside the numbered steps

In the [reward comparison](README.md), both the short-first and shuffled-reward
models solved 58 of the same 60 questions. On 56 of those 58, both wrote a
single ordered sequence of lines numbered 1 through 12. **On all 56, the
short-first model spent fewer tokens on the text of the numbered steps.**
These questions cover all ten development sets.

| Part of the reply, tokens summed over 56 pairs | Shuffled | Short-first | Saved |
|---|---:|---:|---:|
| Before the numbered lines | 2,100 | 1,895 | 205 |
| Step labels | 1,008 | 672 | 336 |
| Text following the labels on those lines | 15,492 | 8,913 | 6,579 |
| Unnumbered lines between steps | 44 | 0 | 44 |
| After the last numbered line | 1,842 | 444 | 1,398 |
| Final answer and remaining token overhead | 448 | 448 | 0 |
| Total | 20,934 | 12,372 | 8,562 |

The step text accounts for **76.8%** of the saving (6,579 of 8,562 tokens).
Restricting the comparison to the 53 pairs with 12 consecutive lines gives
76.5% (6,158 of 8,049). The short-first lines contained every expected
destination count on 668 of 672 steps, compared with 672 of 672 for shuffled.
We counted digit sequences after the line label, requiring repeated values
to appear with their full multiplicity. A number can be attached to the wrong
bin or occur by chance. These counts describe visible text only.

## Selection and measurement

This is exploratory. We chose the parsing rule after viewing replies. Only
one reward permutation, training seed and sampling seed enter this comparison.
The reversed-reward arm plays no role in selecting the pairs. We exclude two
pairs with a wrong answer and two further pairs without an unambiguous layout.
Across those four pairs, short-first generated 961 tokens and shuffled 2,658.
Even assigning every excluded short-first token and zero excluded shuffled
tokens to step text leaves 5,618 of the full 10,259-token saving there (54.8%).
This is a bound on the chosen accounting convention, not a statistical interval.

A label starts a physical line, optionally with spaces and the word “Step”,
and ends at its number. The step text includes subsequent punctuation and the
line ending. We re-encoded each saved reasoning string in full with the pinned
Inkling tokenizer and assigned each token by its starting character. We checked
that decoding recovered the exact visible text. For all 112 included replies,
the recorded generated length exceeded the re-encoded reasoning and answer
length by exactly seven tokens. That residual cancels between models. The
archived replies do not contain the original token IDs, so this attribution
is a reconstruction. It does not establish how Inkling represents state internally.

To reproduce the [breakdown](text.json), run the [analysis](../../rank_text.py)
with the Halo environment's tokenizers package and the release tokenizer file
from revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The script verifies
the tokenizer digest and archived experiment before analysis.

```bash
python -m competition.state_tracking.rank_text /path/to/tokenizer.json \
  | cmp - competition/state_tracking/results/rank-direction-1/text.json
```

## Does the reward save more tokens on steps that cannot affect the answer?

We found **no consistent evidence of selective shortening**. This exploratory check
uses the same 56 paired successes and the same boundaries as above. The inventory
interpreter works backward from the requested bin to find the operations that feed
its final count. For example, copying a new value into a bin can make an earlier
addition to that bin irrelevant.

| Step bodies | Steps | Shuffled tokens | Short-first tokens | Mean tokens saved per step |
|---|---:|---:|---:|---:|
| On the answer path | 290 | 7,228 | 4,017 | 11.07 |
| Outside the answer path | 382 | 8,264 | 4,896 | 8.82 |

The two groups contain different mixes of operations. To compare like steps, we
adjusted for each question and for each step position within its question set.
Within a set, a given position always uses the same operation and amount. For
each set we subtracted the row and column means from both the off-path indicator
and the savings matrix, then added back the set mean. We pooled the products of
the two residuals and divided by the sum of squared indicator residuals. Positive
values mean greater savings outside the answer path.

After adjustment, off-path steps were **0.61 tokens shorter relative to the
shuffled comparison**. Off-path lines were actually slightly longer in both
models, by 0.93 tokens for shuffled and 0.32 for short-first. The difference
in savings was positive in six of ten sets. Omitting one set at a time gave
−0.18 to +1.46 tokens. On the 53 pairs with consecutive lines the estimate was
+0.44 and the omission range was −0.39 to +1.32. These are sensitivity ranges.
The 672 steps share questions and sets.

The reward clearly shortened the written record in both groups. Bin names,
values and references to the queried bin can still differ. Selection on correct,
numbered replies also limits the comparison. We cannot infer which steps the
model attended to or whether any particular line was necessary.

Reproduce the [step comparison](relevance.json) with the same tokenizer as above.

```bash
python -m competition.state_tracking.rank_relevance /path/to/tokenizer.json \
  | cmp - competition/state_tracking/results/rank-direction-1/relevance.json
```
