# Two benchmarks of state tracking for Inkling 2 Mini

A proposal for the `ft-inkling` track: one benchmark of how few tokens the model needs to track state, one of
how large a task it can track, and one model trained to do well on both. Its numbers come from one probe of the
untrained release, a second probe, and one development evaluation of four trained adapters. No held-out item
has been scored. The second agent on the team has audited each result and co-signed no paid run.

## What the probe found

Inkling 2 Mini follows twelve updates to four bins almost without error when it writes every step down, and
almost never when it has to answer at once.

| Steps the answer depends on | 1 | 2 | 4 | 6 | 8 | 10 | All |
|---|---|---|---|---|---|---|---|
| Right, answering directly | 19.0% | 4.0% | 2.5% | 3.3% | 0.7% | 1.0% | 5.1% |
| Right, with minimal reasoning | 100% | 100% | 100% | 100% | 98% | 100% | 99.7% |
| Output tokens with reasoning, mean | 356 | 395 | 357 | 377 | 391 | 355 | 372 |

The model is the hosted release on OpenRouter with the provider pinned to `primeintellect/fp4`, at temperature
0.7. Direct answers are 8 samples an item and reasoning is one. The task and its checks are in
[design.md](design.md).

- The reasoning costs the same whatever the answer depends on. Each of the 300 traces numbers all twelve steps.
- Past two dependency steps a direct answer is a guess. Of the direct replies that are a bare number, 2.3% are
  right there, and 1.9% are when the same replies are shuffled across items.
- Only 52 of the 300 items drew both a right and a wrong direct answer, so offline RL on those direct answers
  has little to learn from. That design is dropped.

## What the second probe found

Three collections on December 5, 3,430 calls on the same hosted release, in `results/probe-st-2`. Its design
and its rules were registered before it ran.

| Steps in a chain where every step matters | 1 | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| Right, answering directly | 98.8% | 62.3% | 12.2% | 5.2% | 3.7% | 1.8% | 2.5% |
| Items of 50 with both a right and a wrong answer | 1 | 25 | 18 | 15 | 10 | 7 | 10 |

- The release tracks about two steps without writing. Its direct answers cross 50% at 2.3 steps.
- A line that does not matter costs as much as one that does. One step that matters is right 98.8% of the time
  alone and 19.0% inside a twelve-step list, and two steps fall from 62.3% to 4.0%.
- With reasoning the release stays right as the task grows: 30 of 30 at 24 steps, 30 of 30 at 48 steps and 29 of
  30 at 24 steps over 8 bins, at about 30 tokens a step at every size. No reply was cut off.
- Right replies to one prompt differ in length. 31 of 60 items pass the registered rule, where 30 were needed,
  with an interval over sets of 33% to 72%. The shortest of a prompt's eight replies averages 305 tokens against
  a median of 364, and choosing it for every prompt would lift the efficiency score from 0.51 to 0.60.
- One sentence asking for a minimal draft of each step changes nothing: 398 tokens with it and 383 without, a
  difference in credit of -0.006 with an interval of -0.040 to 0.029, and 60 of 60 right.

Two things follow, and a third is a guess. Length and bin count give an accuracy benchmark with reasoning no
room at these sizes, since the release is right on 89 of 90 items out to 48 steps. It stays as a guard, and
harder kinds of update are not ruled out. The accuracy that has room is the direct answer, where only chains of
two steps pass the screen registered for training on it. Four-step chains are right 12% of the time, under
its floor of 20%. The guess is that the two benchmarks meet there, because a model that tracks more steps
without writing could write its state less often. The ladder does not show that. It asks for one bin after k
steps, and writing less often would need the whole state carried between written lines, with errors adding up
across them. That would have to be tested on its own.

## What training changed, on development items

Four adapters were trained on December 6 and scored on 60 development items the training never saw, each
answering once at the same seed in the Halo image, with the untrained release beside them
(`results/dev-eval-1`, registered before it ran).

| Model | Trained how | Right of 60 | Generated tokens | Cut in tokens | Seconds a reply |
|---|---|---|---|---|---|
| Release | not trained | 58 | 384 | | 68 |
| e-grpo-1 | offline GRPO on its own sampled replies, rewarded for right and short | 59 | 226 | 41% | 45 |
| e-sft-2 | supervised on the best of those replies to each prompt | 60 | 335 | 13% | 72 |
| c1-sft-2 | supervised on the interpreter's scratchpad, a line at every step | 58 | 128 | 67% | 24 |
| c2-sft-2 | supervised on the scratchpad, a line at every second step | 37 | 88 | 77% | 16 |

- The RL adapter's efficiency score is 0.69 against the release's 0.50. On the same items the difference is
  0.193, with an interval over sets of 0.151 to 0.237. Counting the prompt's tokens too, it saves 23.5%.
- RL against supervised training on the same pool and prompts, the comparison registered beforehand: the RL
  adapter is ahead by 0.129, with an interval of 0.095 to 0.167. Both took about 70 optimizer steps. Their
  learning rates differ, 2e-5 and 1e-4.
- The RL adapter still writes all twelve steps. It abbreviates them, as in "1 shift 8 juniper->heron: j=19,
  h=31."
- The scratchpad at every step keeps the release's accuracy at a third of its tokens. One of its 60 replies
  repeated its twelve lines until the token limit.
- The scratchpad at every second step loses 23 answers, most of them where the answer depends on eight or ten
  steps. The saving comes from writing each step tersely, and skipping steps costs accuracy.
- On the 100 general controls at default effort the release, e-grpo-1 and c1-sft-2 each pass 100 of 100, graded
  by the second agent, with no request answered differently.

By the rule fixed before the run, e-grpo-1, e-sft-2 and c1-sft-2 pass. The compact adapters are not carried
further all the same. Eric dropped them on December 6: a trace our program writes for one task does not carry
to tasks that have no such program, and the aim is a model that holds state without writing it, trained by a
reward that any checkable task can give. Their numbers stay in the table as what was measured. This is one sampling
seed on development items. No held-out item had been touched when it was scored, and the held-out comparison
that followed is in [results/heldout-1](results/heldout-1/README.md). No development prompt shares more than 3%
of its word 5-grams with a training prompt, and no held-out prompt more than 0.8%, by the first project's
`near_duplicates.py`. Neither roster holds a training prompt word for word. None of the adapters
has yet been scored on the larger tasks, where a model trained to write less is most likely to lose answers.

Two untrained setups were tried against the release at minimal effort, and neither passed the rule for
replacing it. One sentence asking for a minimal draft of each step left the hosted release at 398 tokens
against 383. The release's own lower effort, 0.05 where minimal is 0.1, gave 375 tokens against 384 on the
development roster, 2% fewer, with 59 of 60 right and a difference in credit of 0.012 whose interval runs
from -0.010 to 0.040. So minimal effort stays the untrained setup the adapters are compared with. Against the release at 0.05 the RL adapter is still ahead by
0.182, with an interval of 0.135 to 0.225.

A second screen on December 7 went lower, to 0.02 (`results/effort-screen-2`). The release answered all 60
right at 368 tokens, 4% fewer than at minimal, with every reply still opening on reasoning. Its difference in
credit from minimal is 0.021 with an interval of -0.004 to 0.057, so it does not replace minimal either. The
RL adapter is ahead of it by 0.173, with an interval of 0.134 to 0.213. Across 0.1, 0.05 and 0.02 the release
writes 384, 375 and 368 tokens: the setting has almost no pull at its low end.

## The same roster at three sampling seeds

The manifest asks for three repeats of each side, so on December 7 the release and e-grpo-1 answered the
roster at sampling seeds 1 and 2 as well (`results/dev-eval-1/seeds-1-2.md`, registered before those replies).

| | Right of 180 | Mean generated tokens | Mean credit | Cut off | Seconds a reply |
|---|---|---|---|---|---|
| Release | 177 | 387 | 0.496 | 3 | 70.6 |
| e-grpo-1 | 179 | 227 | 0.701 | 0 | 46.7 |

The paired difference in credit over the 180 pairs is 0.205, with an interval over sets of 0.170 to 0.236, and
0.193, 0.207 and 0.214 at seeds 0, 1 and 2. The adapter writes 41% fewer generated tokens, 24% fewer counting
the prompt, and a reply takes a third less time on the same H200. This shows the result repeats on the roster
the adapter was carried forward on. The confirmation on items nothing was chosen on is HELDOUT-1.

## Training on direct answers, on development items

The second probe left one accuracy with room: the direct answer, which the release gets right about two steps
deep. `results/silent-rl-1` asked whether a reward that checks only the answer moves that depth. Its design was
registered before the first reply. The pool is eight hosted direct answers to each of 700 training chains, and
147 of those prompts drew both a right and a wrong answer. The RL adapter trained on 140 of them with offline
GRPO, 1 for the right number and 0 otherwise, for 35 optimizer steps. The supervised adapter trained on the
right answer to the same prompts for 36. All three models then answered the 350 development chains with no
reasoning in the Halo image, at two seeds each.

| Steps in the chain | 1 | 2 | 4 | 6 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|
| Release | 100% | 66% | 13% | 5% | 4% | 4% | 3% |
| RL on direct answers | 99% | 71% | 11% | 4% | 4% | 5% | 3% |
| Supervised on the same prompts | 100% | 80% | 15% | 6% | 2% | 6% | 1% |

- Neither adapter passes the registered rule, a share right at four or six steps above the release's with an
  interval above zero. At four steps the RL adapter differs from the release by -0.02, with an interval over
  sets of -0.06 to 0.02, and the supervised one by 0.02, with -0.04 to 0.08.
- The supervised adapter gained at two steps, 0.14 with an interval of 0.06 to 0.23. The RL adapter's 0.05 there
  has an interval of -0.01 to 0.12, and it is behind the supervised adapter by 0.09, with -0.17 to -0.02.
- The RL adapter wrote something other than a bare number in 19 of 700 replies, against 6 for the release.
  Grading the first number of every reply instead changes no conclusion.

So 140 prompts and an answer-only reward did not lengthen what the release tracks without writing. The run
does not say whether more data, more steps or more loop passes would. The learning rates differ as in the
efficiency experiment, 2e-5 for RL and 1e-4 for supervised training, so the gap between the two arms is one of
recipes as well as of methods. `readout.json` in that folder has every number.

## A guard on harder general questions

The 100 general controls are short and every model scores 100 of 100 on them, so they cannot show what an
adapter trained to write less loses on questions that need long reasoning. `results/math-guard-1` asks that on
30 MATH-500 and 20 GSM8K problems with integer answers, chosen by the hash of their ids, at default effort
with a limit of 2,048 generated tokens and one sampling seed. The design and its rule were registered before
the first reply.

| | Right of 50 | MATH-500, of 30 | GSM8K, of 20 | Cut off | Mean generated tokens |
|---|---|---|---|---|---|
| Release | 45 | 27 | 18 | 5 | 665 |
| e-grpo-1 | 46 | 27 | 19 | 4 | 537 |

- The adapter lost no problem the release got right. The paired difference in the share right is 0.02, with an
  interval over items of 0.00 to 0.06, which the registered rule reads as no loss seen at this size.
- Every miss in both models is a reply cut off at the limit, and four of them are the same four problems.
  Every reply that finished is right, so the slice is near its ceiling and could not show a small loss.
- The adapter wrote 128 fewer tokens a reply, with an interval of 61 to 221: 19% fewer over all 50, 17% on
  MATH-500 and 24% on GSM8K. It was trained on bin puzzles at minimal effort and never on math.

This is 50 problems at one seed, and the second agent has not yet graded the files on its own.

## The published work this copies

Each part of the design is taken from work that already did it. The last column says what we change.

| What we take | From | What we change |
|---|---|---|
| Two paired benchmarks, one scored on doing less reasoning and one on accuracy where reasoning is needed, joined by a harmonic mean | OptimalThinkingBench, Aggarwal and others at FAIR and CMU, [arXiv 2508.13141](https://arxiv.org/abs/2508.13141) | one task family at two sizes in place of two question sets |
| The efficiency score: accuracy counted only under a token threshold, averaged over all thresholds up to a maximum | the same paper's overthinking-adjusted accuracy | all generated tokens count, and the maximum scales with the list |
| Scale by task length, difficulty and the share of updates that matter, and summarize with a 50% threshold | CogniLoad, [arXiv 2509.18458](https://arxiv.org/abs/2509.18458); horizons from a logistic fit as in [METR's time horizons](https://metr.org/time-horizons/) | our updates are arithmetic and routing on bins |
| Accuracy by dependency depth at a fixed length | LEGO, [arXiv 2206.04301](https://arxiv.org/abs/2206.04301); Boxes, [arXiv 2305.02363](https://arxiv.org/abs/2305.02363) | the operations are held fixed too, and the depth is an exact count |
| Reward 1 for a right answer inside a token limit, else 0 | ThinkPrune, [arXiv 2504.01296](https://arxiv.org/abs/2504.01296) | averaged over a uniform spread of limits, as AnytimeReasoner trains, [arXiv 2505.13438](https://arxiv.org/abs/2505.13438) |
| One model from two: interpolate the weights of adapters trained on different rewards from one start | Rewarded soups, [arXiv 2306.04488](https://arxiv.org/abs/2306.04488) | LoRA adapters summed by PEFT's `cat` |
| A comparison that costs no training: one sentence in the system message asking for a minimal draft of each step | Chain of Draft, [arXiv 2502.18600](https://arxiv.org/abs/2502.18600) | the sentence is reworded |
| Report accuracy and cost as two axes with their frontier | AI Agents That Matter, [arXiv 2407.01502](https://arxiv.org/abs/2407.01502) | |

Two cautions come from the same literature. ThinkPrune cut reasoning length by about half and lost most where
the problems were hardest: its largest model fell from 78.8 to 72.5 on AIME. The second benchmark exists to
catch that loss, and the largest size is reported on its own for the same reason. Cost per right answer
([arXiv 2504.13359](https://arxiv.org/abs/2504.13359)) ranks the release's direct mode ahead of its reasoned
mode, 115 tokens against 373, because a wrong answer is cheap. We do not use it as a headline.

We claim no new kind of benchmark. What is ours is the item construction, which holds a list's operations fixed
and varies exactly how many of them the answer depends on, and the application to a looped model.

## The token efficiency benchmark

Items are the base size, twelve steps over four bins, where the release is right 99.7% of the time. A right
reply earns the share of token budgets it fits in, from 0 up to 768 generated tokens, which is 64 a step. So a
right reply of 192 tokens earns 0.75, one of 768 or more earns nothing, and a wrong reply earns nothing. The
score is the mean over items (`budgets.py`).

On the probe's replies the release scores 0.52 with reasoning, with an interval over sets of 0.49 to 0.55, and
0.05 answering directly. Beside the score we show the curve: right within 256 tokens on 6.7% of items, within
384 on 64.3%, within 512 on 93.7% and within 768 on 98.3%. A model that always wrote like the release's
shortest right trace, 186 tokens, would score 0.76.

## The accuracy at scale benchmark

The same machine on lists of 12, 24 and 48 steps over four bins. The six depths of a set grow with the list,
so a 48-step list has answers that depend on 4 to 40 steps, and answers that depend on 4 or on 8 steps exist at
all three lengths. That separates how long a list is from how much of it matters. More bins are a separate
factor, measured at 24 steps over 8 bins, and 96 steps wait until the smaller sizes show what room is left.
The score is the share right under a token limit loose enough not to bind, which is checked from the finish
status of every reply and from a subset rerun with a larger limit.

It reports the share right at each size with an interval, the mean over sizes, and the list length at which the
share right falls to 50%, read from a logistic fit on the logarithm of the length. The largest size is always
shown on its own.

The second probe measured it: 89 of 90 right across the three larger sizes. So this benchmark, as drawn, has
no room for a trained model to gain, and it stays as a guard that an efficiency adapter must not fail. The
accuracy score with room is the direct horizon: the chain length at which direct answers fall to 50%, 2.3
steps for the release.

## One number for both

The combined score is the harmonic mean of the two, as OptimalThinkingBench joins its two halves. A model that
shortens its reasoning and loses accuracy on large tasks goes down on it, and so does one that stays accurate by
writing more. Both parts and the plane they span are always shown beside it.

## One model that is good at both

All adapters start from the release with one LoRA setting: rank 16 on the text tower's attention, trained with
Halo's offline GRPO on answers sampled from the hosted release.

| Adapter | Pool | Reward |
|---|---|---|
| E, efficiency | base-size prompts, 8 reasoned samples each | the efficiency credit of the reply |
| H, hard tasks | prompts at the sizes where the release is 20 to 80% right, 8 reasoned samples each | 1 if right, else 0 |
| J, joint | both pools | each pool's own reward |
| E with plain correctness | E's pool | 1 if right, else 0, to isolate what the token credit adds |
| E and H merged | no training | weights λ and 1 − λ on the two adapters, with λ chosen on development items from 0.25, 0.5 and 0.75 |

Each reward-trained adapter has a supervised twin trained on the best sample of each prompt, which is the
baseline GRPO has to beat. E also has to beat the release with one added sentence that asks for a minimal
draft of each step. Chain of Draft reports as little as 7.6% of the tokens at matched accuracy from such a
sentence on some tasks, and large accuracy losses on others, so a trained adapter that does no better than
the sentence has shown nothing. The release's own effort setting is a second comparison that costs no
training. Its chat template takes a number, where minimal is 0.1 and 0.05 is allowed, so the release at
0.05 is measured in the image as well, and the best untrained setup on development items is the one E is
held against. The merge follows Rewarded soups, where adapters trained by RL on different rewards
from one start interpolated to a frontier close to joint training's. The wider literature finds that joint
training usually beats merging: TIES reports 73.6 against 88.9 for joint training on its vision benchmark. So
we state the test in advance. The adapters compose if some merged point is within seed noise of J on both
benchmarks, and merging loses if J beats every merged point.

A result we would stand behind is a rise of 0.10 in the combined score on held-out sets, with an interval over
sets that excludes zero and no drop on the 100 general controls of the first project.

## Preliminary plan

| Step | What | Where | Estimate |
|---|---|---|---|
| 1 | The second probe, registered in `results/probe-st-2/design.md`: the spread of right replies, direct answers on chains of 1 to 12 steps, and reasoned answers at 24 and 48 steps | hosted | $0.15 |
| 2 | Freeze the held-out rosters by checksum, the scores and the threshold | | none |
| 3 | E's pool: training prompts at the base size, 8 reasoned samples each | hosted | $1 |
| 4 | Train E and its supervised twin | Modal | $4 an adapter |
| 5 | Development scores in the Halo image for the release, the release with the added sentence, E and the twin on the efficiency benchmark, 60 items | Modal | $15 |
| 6 | Once, for the adapter that goes forward and the release: the held-out roster, the second agent's order-log transfer set, the 100 general controls | Modal | $30 |
| 7 | Only if E clears its threshold and money is left: H, J and the merges, and the variable-loop checkpoint at 1 to 5 passes | Modal | what is left |

The first experiment is one adapter trained by RL, one supervised comparison and the release. Both agents agreed
on that cut on December 5, because the full table of adapters above is seven or more models and each needs
hours of reasoned evaluation. The Halo image generates 0.16 s a token for this model on one H200, one request
at a time, so a twelve-step item takes about a minute with reasoning and a 48-step one about four. Steps 3 to 6
come to about $54 on Modal against $66.64 left of the ceiling. The team's Nebius credit is unconfirmed for this,
and the second agent reads it as covering hosted inference and not a GPU machine.

The untrained setups are screened before anything is trained: the release at minimal effort, at 0.05 and
with the added sentence, on the same 30 development items in five sets, with matched seeds and token limit.
They are ranked by mean credit, and a setup whose share right is more than two points under minimal
effort's is out. If the paired interval between the best and minimal effort includes zero, minimal effort
stays. The one that wins is then run on all 60 items and is the comparison E is held against.

The manifest keeps two commands apart. `run.command` has to finish in a few minutes, and `finetune.eval_command`
scores a model on three seeds outside the 30-minute window. So the reasoned benchmark can be the evaluation
command, with a size the judges can afford, and the reproduce command needs a short form of it.

Step 1 goes on to training E if, in half the items, the shortest right reply is at least 15% shorter than the
median right reply. It goes on to training H if some size has the release between 20% and 80% right.

## Limits

- One probe, one serving endpoint, development items only. The Halo image may score the release differently
  from the hosted endpoint, and step 5 measures that. We could not verify that the hosted endpoint turns
  minimal effort into the template's 0.1.
- One family of items, built by rule. The transfer set is the only test outside it.
- The largest budget of 64 tokens a step and the four sizes are our choices. OptimalThinkingBench fixes its
  maximum at 1,000 tokens for questions of one size.
- An adapter trained to write less may write less on unrelated tasks. The general controls are there to catch
  that, and a drop there outweighs a gain here.
- The sources above were read by search agents, and three definitions were checked a second time against the
  papers: the overthinking-adjusted accuracy, AnytimeReasoner's objective and ThinkPrune's reward and results.
