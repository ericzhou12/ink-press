# Could the choice of sampling seed explain the shorter replies?

On **all 60 development questions**, the longest of three GRPO replies used fewer generated
tokens than the shortest of three replies from the original model. The closest pair used
217 and 221 tokens. Even that four-token margin was positive. Across questions, the median
gap was 95.5 tokens and the largest was 274.

![Tokens saved for each question, sorted from four to 274. The four questions with a missed answer are marked in orange.](sampling-ranges.png)

## Give the original model every advantage among the saved replies

Pick one reply per model per question. Allow the choice to change on every question,
even after seeing the outcomes. The smallest possible percentage saved is one minus
the sum of the GRPO maxima divided by the sum of the original minima. Every other
choice decreases the numerator or increases the denominator, or both.

| Questions | Original, shortest | GRPO, longest | Minimum saving |
|---|---:|---:|---:|
| All 60 | 20,105 | 14,459 | 28.08% |
| 56 with all six answers correct | 18,644 | 13,330 | 28.50% |

These totals count generated tokens in the selected replies. The second row removes
all four questions with a miss, including the three where the original model hit the
limit. The result on those 56 questions is descriptive because correctness determines
membership.

## Count the cost of mistakes

Repeat the selection separately for the original efficiency score. A correct, normally
finished reply earns the fraction of its 768-token allowance left over. A wrong or
truncated reply earns zero, however short it is. Pick the original model's **highest**
score and GRPO's **lowest** on each question. The means are 0.56369 and 0.67591,
so even that choice leaves a gain of 0.11222. GRPO leads on 59 questions and loses on
one, where a normally finished GRPO reply was wrong. All ten six-question sets have
positive mean differences, ranging from 0.0556 to 0.1747.

This retrospective check addresses sensitivity to pairing the observed draws. It
does not estimate the cost of generating three replies and selecting one in use.
There are still 60 questions in ten related sets, one training seed and three
sampling seeds. The nine pairings per question reuse the same six replies. Future
draws may overlap. The [original 41.46% saving](README.md) averages all attempts.

## Reproduce offline

From the repository root, run the following with Python 3.12 or 3.13.

```sh
python -BS -m competition.state_tracking.sampling_ranges
```

The command verifies both archived job layouts and counts one copy. To regenerate the
plot, use Python with Matplotlib and append `--plot sampling-ranges.png`, omitting
`-S`. The [tests](../../test_sampling_ranges.py) independently enumerate all nine
pairings per question in the other archive.
