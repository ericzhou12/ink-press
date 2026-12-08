# Rewarding shorter correct answers cut token use by 31.2% on other tasks

The two GRPO runs used the same training replies and seed. One gave higher
rewards to shorter correct replies. The other shuffled those rewards among
correct replies to the same question. On the 100 primary Reasoning Gym
questions, the short-first model used 32,328 generated tokens against 46,994
and answered 99 correctly against 97. It was shorter on 83 questions.

The [registered test](design.md) passed. Short-first minus shuffled was
−146.66 tokens per question, with a paired 95% bootstrap interval of
−193.16 to −104.77. The rule allowed up to two fewer correct answers.
This comparison isolates reward assignment for one training seed and
one shuffle on a reused roster. It cannot establish an accuracy gain.

## Where the 14,666 tokens went

| Outcome | Questions | Short-first tokens | Shuffled tokens |
| --- | ---: | ---: | ---: |
| Both correct | 96 | 29,685 | 42,177 |
| Only short-first correct | 3 | 2,353 | 4,608 |
| Only shuffled correct | 1 | 290 | 209 |
| Neither correct | 0 | 0 | 0 |

The 96 shared successes account for 12,492 tokens, or 85.2% of the net
saving. All three short-first wins came when the shuffled model hit the
1,536-token limit. On the sole loss, short-first finished normally and
used 81 more tokens than the correct shuffled reply.

Charging every mistake the full allowance raises the short-first total
to 33,574 and leaves the shuffled total at 46,994. The gap is still 13,420
tokens. This [penalty calculation](sensitivity.md) checks whether an early
mistake could explain the saving. Actual generation used the counts above.

## How much depends on the task mix?

Excluding the two tasks named in advance, binary alternation and string
splitting, gives 79 correct out of 80 for each model. The paired mean
difference is −109.91 tokens, with a 95% interval of −155.69 to −71.58.
On the 20 separate controls the models scored 20 and 19, respectively,
with a mean difference of −183.15 tokens.

The two biggest contributors were `ab` and `string_splitting`. Together
they account for 9,197 tokens, or 62.7% of the net saving. Removing them
leaves the smallest saving and the only reversal in correct counts among
the [45 possible task pairs](sensitivity.json).

| Short-first minus shuffled over the remaining 80 questions | Minimum | Maximum | Negative / tied / positive |
| --- | ---: | ---: | ---: |
| Generated tokens | −14,364 | −5,469 | 45 / 0 / 0 |
| Tokens charging each mistake 1,536 | −14,074 | −4,223 | 45 / 0 / 0 |
| Correct answers | −1 | +3 | 1 / 7 / 37 |
| Correct answers by 768 tokens | +2 | +13 | 0 / 0 / 45 |

The panels overlap. The 768-token count reads the original replies
retrospectively. On all 100 questions it was 95 against 83. Neither
analysis replaces the primary test.

## Scope and verification

The submitted adapter used training seed 0. Its [separate comparison
against SFT](../gym-sft-1/paired-audit.md) missed the accuracy requirement
on these same questions. The seed-2 reward experiment leaves that result
and the entry unchanged.

The [raw archive](raw/finished.sha256) at `e54493c0` preceded the independent
[grades and readout](readout.json) at `4a6a2aab`. A recount using the two
grade exports and the reply metadata matched every task row, all three
aggregate rows, the intervals and the decision. From the checkout root
with Python 3.12 or 3.13, run the commands below without any answer key.

```sh
d=competition/state_tracking/results/reward-transfer-1
set -- "$d/raw" "$d/grades_ordinary.jsonl" "$d/grades_permuted.jsonl"
python -BS -m competition.state_tracking.gym_paired_recount reward "$@"
python -BS -m competition.state_tracking.reward_transfer_sensitivity "$@" | cmp - "$d/sensitivity.json"
```
