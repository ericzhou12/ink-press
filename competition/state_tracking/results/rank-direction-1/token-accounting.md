# Did Inkling write less, or did the same amount of writing get cheaper to encode?

**Inkling wrote less.** On 177 development pairs where both models finished, the entry
used 41.4% fewer reasoning tokens and 46.2% fewer characters in that channel.
Encoding 100 characters took **more** tokens on average, rising from 37.1 to 40.4.
A separate comparison that kept the training replies fixed and shuffled their rewards
shows the same pattern.

| Development comparison | Both finished | Reasoning tokens | Characters | Tokens per 100 characters | Pairs with a higher token cost per character |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Release → entry](../paired-dev-1/) | 177/180 | 65,964 → 38,638 | 177,827 → 95,652 | 37.1 → 40.4 | 156/177 |
| [Shuffled → short-first reward](README.md) | 59/60 | 22,352 → 12,640 | 61,156 → 31,184 | 36.5 → 40.5 | 54/59 |

The comparison includes mistakes. For the token breakdown we require two normal
stops so that we can separate complete turns into their parts. Counting characters
also works for unfinished text. Including the saved prefixes, the entry wrote fewer
reasoning characters on **180 of 180** pairs (from 184,564 to 97,351 in total). The
short-first model did so on **60 of 60** against shuffled (from 63,444 to 31,681).

The first row compares training seed 0 with the release at three sampling seeds.
The second compares two adapters trained at seed 2, with one reward permutation
and one sampling seed. They reuse the same 60 questions. We count the paired rerun
once and keep the two comparisons separate. These are retrospective observations
about written text. They cannot establish that internal computation fell by the same
fraction, that all useful information survived, or that tracking accuracy improved.

## What the training signal distinguished

We rebuilt all **2,256 training completions** and, separately, **144 validation
completions**. Every sample contained seven turn markers and a single final-answer
token. Only the reasoning channel varied in token count. Each group held eight
distinct token sequences. The rendered prompt and completion lengths matched every
hosted count. Neither recipe cap cut a sequence. Recomputing the reward from the
rendered lengths and correctness reproduced every recorded value.

On the training split, keep mistakes tied below all correct replies and replace the
length measure used to order correct replies. The first row recovers every original
rank, including ties. Other ways of measuring brevity disagree even about which
samples should receive a positive advantage.

| Prefer less of this quantity | Groups with a rank change / 282 | Best set changed | Scores changed / 2,256 | Strict sign flips | Groups left without contrast |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning tokens | 0 | 0 | 0 | 0 | 0 |
| Reasoning characters | 261 | 86 | 1,184 | 306 | 0 |
| Whitespace-separated fields | 280 | 145 | 1,575 | 532 | 0 |
| Reasoning lines | 282 | 257 | 2,046 | 884 | 8 |
| Final-answer tokens | 282 | 282 | 2,228 | 5 | 280 |

For example, on training item `train-bins-0000::depth-2`, sample 5 used 237
reasoning tokens for 617 characters. Sample 3 used 238 for 606. Both were correct.
The tokenizer favored sample 5, while a character counter would have put sample 3 first.

A change in the best set includes adding or removing a tie. A strict flip crosses
from positive to negative or vice versa, excluding moves to or from zero. A constant
group gets all zeros in this calculation and the recipe drops it. The alternatives
use order alone, with no new budget. The [budget check](reward-resolution.md)
explains why this reproduces the actual clipped ranks for token cost on this pool.
None of the alternative measures was used to train an adapter here. A change in the
input ranks does not predict the size or direction of a change in model behavior.

## Reproduce offline

Use the Halo environment with the local tokenizer files from
`thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
The [audit](../../token_accounting.py) verifies six file digests, rebuilds both
splits against the archived hashes, and uses Halo's [renderer and tokenizer](../../../../halo/data/pipeline/prompt_completion.py)
with the [offline trainer settings](../../../../halo/trainers/grpo/offline/group_rows.py).
It also reconstructs each complete training sequence independently from its two
text fields and marker IDs. Hosted token IDs were unavailable, so the provider
comparison checks lengths only.

For development text we require exact tokenizer round trips and a match to the
recorded length after adding the answer token and seven markers. Characters count
Unicode code points including whitespace. Fields and lines use Python's `split()`
and `splitlines()`. Ratios use totals over each row. No weights or network are needed.

```sh
python -m competition.state_tracking.token_accounting "$INKLING_SNAPSHOT" \
  | diff -u competition/state_tracking/results/rank-direction-1/token-accounting.json -
```

The [aggregate file](token-accounting.json) keeps training and validation separate.
