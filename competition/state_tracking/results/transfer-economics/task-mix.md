# When does shorter work earn more credit?

On the same 100 Reasoning Gym questions, changing which tasks get the most weight
can reverse the efficiency comparison between the submitted adapter and the release.
The controlled reward comparison holds up better. **At training seed 2, rewarding
shorter correct replies beat shuffling those rewards on efficiency credit under
every mix giving each task at most 20% weight.** This describes these saved answers.
The same comparison can still lose on accuracy.

## Keep the answers fixed and change the workload

The original ten tasks each count for 10%. For this retrospective stress test we let
each share vary from zero to twice that, giving the ten questions within a task equal
weight. A mix can drop five tasks entirely. The separate 20 controls stay out.

Count all generated tokens, including mistakes. Then check whether the model still
looks better when an early mistake saves it nothing. Use the project's efficiency
credit with this panel's 1,536-token limit. A correct reply earns the fraction of
the limit remaining and any other reply earns zero. This is equivalent to charging
a mistake all 1,536 tokens. The original transfer tests scored length and accuracy
separately. This analysis leaves their decisions unchanged.

| First model versus comparator | Lower token total | Higher credit | Worst mean tokens saved | Worst credit change | Range of changes in correct answers |
|---|---:|---:|---:|---:|---:|
| [Submitted GRPO vs release](../gym-transfer-1/paired-audit.md) | 252/252 | 246/252 | +11.84 | −0.01294 | −2 to +2 of 50 |
| [Submitted GRPO vs SFT](../gym-sft-1/paired-audit.md) | 248/252 | 243/252 | −8.64 | −0.00684 | −3 to 0 of 50 |
| [Short-first vs shuffled rewards](../reward-transfer-1/paired-audit.md) | 252/252 | 252/252 | +36.14 | +0.00730 | −1 to +3 of 50 |

Each column counts or bounds the 252 ways to choose five equally weighted tasks.
These are overlapping subsets, so **246/252 is not a probability of success**.
The extremes also bound every permitted fractional mix. Each mean difference is
linear in the task shares. Moving weight to a task with a smaller difference can
only lower the result. The smallest possible mean therefore puts 20% on each of
the five smallest differences. Reverse the order for the maximum.

## A concrete reversal

All three rows have their worst token and credit differences on the same five tasks.
They are base conversion, basic arithmetic, chain sum, decimal chain sum and spelling
backward. The submitted adapter gets 47/50 with 11,050 tokens. The release gets 49/50
with 11,642. The 592-token saving reverses to a 994-token deficit when every mistake
costs the full allowance. SFT gets 48/50 with only 10,618 tokens. In all four subsets
where SFT uses fewer tokens than the submitted adapter, it also gets more right.

For the reward comparison on those five tasks, short-first gets 49/50 against
50/50. It saves 1,807 tokens, or 561 after the penalty. Raw length falls on all ten
tasks individually. Credit does fall on spelling backward alone, so the bound on
each task's share matters.

The comparisons reuse one roster, one decoding seed and one permutation for
the reward control. Seed 2 is a mechanism check. The submitted adapter uses
seed 0. Ten questions per task give little information about another draw.
The 20% ceiling was chosen after seeing the data. These are exact bounds on
reweighting this sample, with no guarantee for new questions or a new task.

Recompute from the sealed replies and existing grades with
`python -BS -m competition.state_tracking.task_mix`. In the [output](../../task_mix.py)
divide the credit numerator by 50 × 1,536 for mean credit change. The
[tests](../../test_task_mix.py) also recover the extremes by sorting the task effects.
No answer key, inference or new grading is needed.
