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
