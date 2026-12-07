# How many correct answers fit a token budget?

On 60 development questions at three sampling seeds, the offline GRPO adapter finished
**145 of 180 attempts correctly within 256 generated tokens**. The release did so on 17.
At seed 0, where we also have supervised training on the best replies, the counts were
48 for GRPO, 9 for supervised training and 8 for the release, out of 60 each.

![Cumulative correct completions for the release and adapters, with 256 tokens marked](frontier.png)

These are retrospective counts of [DEV-EVAL-1](../dev-eval-1/design.md) replies generated
with a 768-token limit. A budget of *b* counts a correct, normally stopped answer whose
reported generated length is at most *b*. Wrong answers and cutoffs always count against
the denominator. This does not test how a model would adapt to being told a smaller limit.
The original evaluation specified eight budgets. We examined the full curves, their
crossings and the 95% target after seeing results.

## The advantage depends on the comparison

| Generated-token threshold | Release, 180 attempts | GRPO, 180 attempts | Release, seed 0 | Supervised, seed 0 | GRPO, seed 0 |
|---|---:|---:|---:|---:|---:|
| 192 | 0 | 31 | 0 | 0 | 10 |
| 256 | 17 | 145 | 8 | 9 | 48 |
| 320 | 42 | 178 | 16 | 31 | 59 |
| 384 | 94 | 179 | 30 | 44 | 59 |
| 512 | 160 | 179 | 54 | 58 | 59 |
| 768 | 177 | 179 | 58 | 60 | 59 |

The pooled GRPO count is higher than the release at every integer threshold from 130 to
768. At lower thresholds both counts are zero. Separately at each seed the GRPO count
never falls below the release. At 256 the advantage holds in all ten sets of related
questions, ranging from 5 to 16 extra successes per 18 attempts.

**The supervised comparison crosses.** At seed 0 GRPO leads from 165 through 582 tokens,
ties at 583–629, then trails by one answer at 630–768. Supervised training solved all 60
questions given enough room. The case for RL here is strongest under a tight budget.

The smallest budget covering 95% of attempts correctly (171/180) was 293 tokens for GRPO
and 578 for the release. Removing one entire six-question set and all its seeds at a time
gave thresholds of 280–293 and 563–581 respectively. These ranges describe sensitivity
to the particular sets. The 180 attempts share 60 prompts and one trained adapter.

## Where the score came from

A correct length *L* adds one success at each integer threshold from *L* through 767.
Summing those counts and dividing by 180 × 768 gives exactly the mean efficiency credit.
The 768-token endpoint counts for accuracy but adds no area. We verified this identity
against the [existing paired score](../dev-eval-1/readout-three-seeds.json).

| Outcome | Pairs | Contribution to GRPO minus release, in units of 1 / 138,240 |
|---|---:|---:|
| Both correct | 176 | +27,169 |
| Only GRPO correct | 3 | +1,567 |
| Only release correct | 1 | −398 |
| Total | 180 | +28,338 |

GRPO used fewer generated tokens on **all 176 joint successes**. They supplied 95.9% of
the net credit gain. Recovering three cutoffs alone cannot explain the result.

## Time per request

GRPO used 41.5% fewer generated tokens and took less time on 173/180 pairs. Mean recorded
time fell 33.8%, from 70.58 to 46.69 seconds. Dividing total request seconds by total generated
tokens gives 0.182 for the release and 0.206 for GRPO, a 13.0% increase. That ratio includes
fixed prompt work. The [timer](../../../role_conflict/local_model.py) includes rendering,
tokenization, prefill, generation and returning token IDs to the CPU. It excludes model
loading, queueing and parsing. The models ran in separate H200 jobs with the adapter
unmerged. These observations do not isolate decoder throughput.

## Reproduce

From the checkout root, run the following command. Omit the plot option to use just the
standard library. The [script](../../budget_frontier.py) verifies the archived files against
the original manifest and matches every question and seed. [summary.json](summary.json)
contains all crossings, per-seed counts and leave-one-set-out checks. The analysis reads
only the archived development jobs and leaves the ongoing same-job comparison separate.

```bash
python -m competition.state_tracking.budget_frontier --plot frontier.png
```
