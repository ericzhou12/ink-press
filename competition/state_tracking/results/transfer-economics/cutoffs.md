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

## Can two models share the original allowance and still reach 99?

**No fixed split improved on SFT alone at 98/100.** The 99/100 above allows
1,536 generated tokens for each call. Here the two models share 1,536 per
question. This is a second retrospective check of the same 100 primary answers
per model. It excludes the 20 controls.

Give the first model a fixed number of tokens on every question. Keep any
normal stop up to and including that allocation, even a wrong answer. Otherwise
charge the full first allocation, discard the partial reply and try the other
model from scratch on the same prompt. Count its answer only if it fits in the
remainder and passes its archived grade. Neither correctness nor the question's
task determines whether to switch.

| First → second | Correct at 768 + 768 | Most correct across 1,535 splits | Splits tying SFT alone |
|---|---:|---:|---:|
| Release → SFT | 86 | 98 | 150 |
| Release → GRPO | 90 | 96 | 0 |
| SFT → release | 85 | 98 | 98 |
| SFT → GRPO | 90 | 98 | 98 |
| GRPO → release | 88 | 95 | 0 |
| GRPO → SFT | 88 | 98 | 98 |

All 9,210 choices reuse the same answers. The table gives each call at least
one token. A zero allocation at either end simply selects one model. A split
can tie a single model because no first reply finishes in time, or because the
second call is never needed. The maximum is a hindsight upper bound.

### Why the release followed by SFT needs at least 1,765 tokens

Both models miss the same spelling question. To reach 99 they must therefore
get every other question right. Three observations constrain the split.

1. The release needs at least 327 tokens to finish another spelling question
   that SFT misses.
2. Below 1,197 tokens the release leaves one `ab` question unfinished. Its
   SFT answer needs 1,438 tokens, giving a lower bound of 327 + 1,438.
3. At 1,197 or more, a string-splitting question the release never finished
   still needs 1,158 SFT tokens. That requires at least 2,355 in total.

The smaller bound is attainable. At **327 + 1,438**, 48 questions switch and
the two models reach 99 correct with **57,945 generated tokens**. Waiting
for the full release cutoff before allowing a full SFT retry also reached
99 with just four switches and 51,267 tokens. A smaller maximum per question
can cost more across the workload when it discards more unfinished work.
No other ordering reaches 99 under any fixed split with up to 1,536 tokens
per call on these replies.

### One question changes the conclusion

Leave out just the `ab` question with lengths 1,197 and 1,438. The release
followed by SFT now gets 98 of 99 versus 97 for SFT alone, for first
allocations 327 through 378. This is the only one of 100 single-question
omissions that lets any order beat the best remaining single model.
Dropping the entire `ab` task also changes the result, from 88 to 89 of 90.
None of the other nine task omissions produces a gain.

These counts assume that prefix lengths and final answers stay fixed. They
exclude prompt processing and model switching. A live run with shorter
generation limits could behave differently. This analysis covers fixed
splits and a single restart only. It does not recommend a deployment policy.

Run `python -BS -m competition.state_tracking.shared_budget` from the root.
The [tests](../../test_shared_budget.py) compare the interval calculation
against literal replay for every first allocation at four total budgets.
