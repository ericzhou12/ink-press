# Could ten missing replies erase the token saving?

No. The saving survives even the least favorable assignment allowed by the generation limit.
The [held-out comparison](../heldout-1/README.md) observed 44.7% fewer generated
tokens on the 54 questions both the release and GRPO answered. The minimum
saving over **all 60 scheduled questions** is 30.15% against the release and
27.71% against supervised training, rounding both lower bounds down.

These bounds apply only to this roster. They do not measure sampling uncertainty. They need no
assumption about why the two jobs timed out. This retrospective calculation
uses only the [frozen summary](../heldout-1/readout.json). No missing
response was generated, scored or entered into the records.

## Give the missing answers every opportunity to overturn the result

| Model | Saved replies | Missing | Generated tokens recorded | Possible total over 60 |
|---|---:|---:|---:|---:|
| Release | 54 | 6 | 24,440 | 24,440–29,048 |
| GRPO | 56 | 4 | 13,998 | 13,998–17,070 |
| Supervised | 60 | 0 | 23,616 | 23,616 |

Charge each missing GRPO reply all 768 tokens. Give the release its six
missing answers for free. Even then the adapter saves 24,440 − 17,070 =
**7,370 tokens**. Dividing by 24,440 gives the lower bound. Against the
supervised model it saves at least 6,546 of 23,616 tokens. Allowing zero tokens makes this a conservative bound. These bounds concern generated tokens.
They exclude input tokens and elapsed time.

## How many answers could be right by a given length?

Give every absent release reply a correct answer within every threshold and
every absent GRPO reply a miss. The table shows these deliberately unfavorable
counts out of the full 60. Supervised training has no missing replies.

| Generated tokens at most | GRPO at least | Release at most | Supervised actual |
|---:|---:|---:|---:|
| 128 | 0 | 6 | 0 |
| 192 | 1 | 6 | 0 |
| 256 | 36 | 6 | 3 |
| 320 | 53 | 15 | 17 |
| 384 | 54 | 23 | 36 |
| 512 | 56 | 48 | 52 |
| 640 | 56 | 51 | 57 |
| 768 | 56 | 55 | 57 |

**Between the rows**, cumulative counts can only rise. For example, from
384 through 512 tokens GRPO already has 54 correct at the start, while the
release can have at most 48 and supervised training 52 even at the end.
Using the lower endpoint for GRPO and the upper one for its comparator
proves a strict lead over the release at every threshold from 256 through
768. The same argument gives a lead over supervised training from 256 through
512, plus the single reported point at 192. The summary does not guarantee
a lead across the gap from 193 to 255. At 768 the adapter could trail the
supervised model by one correct answer.

The models generated with the original 768-token limit. This counts answers
that fit retrospective thresholds. A new decoding limit could change behavior.
The comparisons use one sampling seed. They cannot establish accuracy on new
questions or isolate the effect of RL from other recipe differences.

## Check the arithmetic

Run `python -BS -m competition.state_tracking.missing_budgets` at the checkout
root. The [calculation](../../missing_budgets.py) verifies the summary digest
and converts each archived rate to an integer count using that arm's graded
denominator. It reports both the grid margins and the inclusive ranges that
follow by monotonicity. The [tests](../../test_missing_budgets.py) check the
reported counts and exhaustively vary a small example between grid points.
