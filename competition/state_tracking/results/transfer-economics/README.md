# Where shorter reasoning pays off

December 7 exploratory research note. These checks use the archived replies and grades.
They leave the registered comparisons, training data and selected checkpoint unchanged.

## What is still worth learning?

The clearest finding is that assigning the highest rewards to the shortest correct
replies changes how much Inkling writes. In the [controlled comparison](../rank-direction-1/README.md),
we held the training prompts, completions, optimizer, seed and reward distribution
within each prompt fixed. Rewarding short replies and shuffling the same rewards
among correct replies both gave 59/60 on development, at 222 and 393 tokens respectively.
The open question is whether **that reward assignment** also explains useful savings
on tasks the model never trained on. The [transfer comparison](../gym-transfer-1/paired-audit.md)
compared the submitted adapter with the release. It cannot isolate that effect.

[Arora and Zanette](https://arxiv.org/abs/2502.04463) already studied rewarding
short correct replies. [Li and colleagues](https://arxiv.org/pdf/2601.06052#page=8)
report cross-domain compression and code answers rescued from truncation.
[OptimalThinkingBench, section 3](https://arxiv.org/pdf/2508.13141#page=4)
defines accuracy at a threshold and then integrates over thresholds. Our credit
adapts that normalized area to all generated tokens, including the final answer.
A reader can ask which thresholds matter in practice.

## When the correct answers arrived

These are cumulative counts for the 100 primary Reasoning Gym questions in
one run with a 1,536-token cap. The model never saw any shorter limit.

| Generated tokens allowed in the recount | Release | GRPO |
| ---: | ---: | ---: |
| 256 | 42 | 45 |
| 512 | 64 | 71 |
| 768 | 78 | 87 |
| 1,024 | 90 | 94 |
| 1,536 | 95 | 95 |

At 768 tokens, 12 questions favored GRPO and three favored the release.
Omitting any one task leaves a lead of four to ten answers. But binary alternation
adds five and string splitting adds four. The other eight tasks together break even.
These two observations are compatible. Dropping either task leaves the other.
The thresholds reuse the same replies. They are exploratory views of a single sample.

## What the saving means in practice

| Dataset | Fewer generated tokens | Fewer tokens including prompts | Less recorded response time |
| --- | ---: | ---: | ---: |
| Reasoning Gym, 100 primary questions | 24.80% | 19.11% | 15.91% |
| CRUXEval-O, 64 questions | 25.87% | 19.02% | 5.04% |
| Math guard, 50 questions | 19.18% | 16.53% | 15.50% |

Each column compares totals over all requests, including failures to finish.
The time column sums recorded seconds for individual requests. It excludes loading,
queueing and training. The code and math comparisons used separate jobs.
Neither token counts nor these timings establish an equivalent reduction in
dollars. Keep the three datasets separate.

## What a White Circle check can see

The [training row builder](../../pool.py) stores the answer in `content` and
the written reasoning in `reasoning_content`. The [pinned Halo scorer](../../../../halo/rewards/scorers/whitecircle.py)
sends message content and tool data. Our samples have no tool calls.
In 280 of 282 training groups, the eight reasoning texts differ but the eight
visible answers are byte-identical. Of 7,817 within-prompt pairs with different
rewards, 7,798 have identical visible answers. The default integration has
no information with which to rank these pairs by reasoning efficiency.
This is specific to how we stored the data and how this scorer formats it.

A separate possibility is to show a policy synthetic excerpts and ask whether
a shorter note dropped a correction that changes the answer. [Yu et al.](https://arxiv.org/abs/2604.22074)
distinguish sufficiency of a written explanation from its causal importance.
[Little](https://arxiv.org/abs/2607.09786) finds that compression can impair
monitoring in a different setting. Neither finding establishes that effect in Inkling.
A useful calibration would cross correctness with brevity, hide the outcome,
and use an exact simulator to label matched examples. Require an advantage
over a simple text check and report false accepts by length before relying on it.
There is no reason to buy labels for deterministic outcomes we can check directly.

## Recommended next experiment

Use the saved short-reward and permuted-reward adapters from training seed 2
on a fresh, separately committed set of non-inventory tasks. Hold the base
checkpoint, three passes, prompts, written effort and sampling settings fixed.
Preselect the tasks and the budget before generation. Use identical questions
in both arms, a generous cap and a specified earlier threshold. Report correct
answers by the threshold and at the cap, answer changes in both directions,
cutoffs and normally finished mistakes. Show performance without the two tasks
identified above. If the advantage occurs only on those tasks, narrow the claim.
If shorter answers lose correctness at the cap, report the tradeoff.

A variable-loop test answers a separate inference question. Its
[research checkpoint](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
has a different training history. It cannot explain the RL effect on the submitted model.
No new generation or external grading was performed for this note.

Reproduce the numerical checks with
`python -m pytest -q competition/state_tracking/test_transfer_economics.py`.

## December 9 follow-up

The [reward control](../reward-transfer-1/paired-audit.md) is complete on the same
100 primary questions. The [threshold analysis](thresholds.md) asks whether
changing the scoring curve or dropping whole tasks reverses the comparison.
