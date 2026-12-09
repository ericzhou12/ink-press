# The same number of wrong answers can hide different risks

The release and the submitted GRPO adapter each got 95 of 100 Reasoning Gym
questions right. A service that watches for the token limit could identify
four of the release's five failures. It would see just one of the adapter's
five failures. The other four ended normally with a wrong answer.

## What if a second model answered only after a cutoff?

This is a retrospective calculation on the [release and GRPO](../gym-transfer-1/paired-audit.md)
and [supervised](../gym-sft-1/paired-audit.md) archives. Keep the first reply
if it finished normally, even when wrong. On a length cutoff, take the second
model's existing reply to the same prompt and count both generations in full.
The choice uses only the first finish reason. Each reply had its own 1,536-token
allowance. No model saw another reply, and no additional requests were made.

| First model | Second on cutoff | Extra calls | Correct / 100 | Wrong normal stops | Final cutoffs | Generated tokens |
|---|---|---:|---:|---:|---:|---:|
| Release | None | 0 | 95 | 1 | 4 | 47,108 |
| Release | SFT | 4 | 99 | 1 | 0 | 51,267 |
| Release | GRPO | 4 | 98 | 2 | 0 | 49,903 |
| SFT | Any or none | 0 | 98 | 2 | 0 | 41,922 |
| GRPO | None | 0 | 95 | 4 | 1 | 35,426 |
| GRPO | SFT | 1 | 95 | 5 | 0 | 35,630 |
| GRPO | Release | 1 | 95 | 5 | 0 | 35,824 |

Using SFT after a release cutoff recovers four answers for 4,159 additional
generated tokens. Starting with GRPO, the only cutoff is on a question all
three models missed. Its four other mistakes never trigger a second attempt.
A system that must catch incorrect answers needs a signal beyond the stop
reason. GRPO's single-pass saving of 6,496 tokens versus SFT came with three
fewer correct answers and failed the original two-answer tolerance.

## How far this goes

Three of the four release recoveries are in `string_splitting` and one in
`ab`. Of all 45 ways to leave out two tasks, removing those two eliminates
every recovery. Removing any one task leaves between one and four. These
omissions reuse the same questions and are not independent trials.

On the separate 20 controls, SFT after a release cutoff stays at 17/20.
GRPO after an SFT cutoff reaches 20/20 from 18/20, tying GRPO alone.
The controls are susceptible to constant answers. They stay separate.

The rule was chosen after seeing the failure counts. The two-model rows can
use up to twice as many generated tokens on a question. They omit prompt
processing, loading and switching time. They do not measure the behavior of
a live service, error recovery on new tasks or the result of spending twice
as many tokens on one model. No registered grade or checkpoint changes.

Run `python -BS -m competition.state_tracking.cutoff_replay` to recompute
all nine choices in each group and every one- and two-task omission from
the six pinned reply and grade files. No solution roster is needed.
