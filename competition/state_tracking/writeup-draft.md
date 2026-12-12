# Inkling 2 Mini follows a list of updates in 41% fewer generated tokens after offline GRPO

Facts draft for Eric and Rex to rewrite in their own words. The rules make the writeup the
participants' text. Every number below comes from a readout under `results/`, named beside it.

Team lead: @ericzhou12. Team: @ericzhou12 and @rexziywbang. Track: `ft-inkling`. Model:
`thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.

## What we did

We post-trained Inkling 2 Mini with Halo's offline GRPO so that it follows a list of updates to a few
quantities in fewer generated tokens and stays right. The reward adapts a published efficiency score, and the
training data is 2,256 replies the release sampled itself.

| | Release | Our adapter |
|---|---|---|
| Held-out questions, unseen wording, one seed, 54 answered by both (`heldout-1`) | 49 right, 453 generated tokens | 54 right, 250 tokens |
| Development questions, three sampling seeds, 180 replies each, both models in one job (`paired-dev-1`) | 177 right, 387 tokens, 69.7 s a reply | 179 right, 227 tokens, 47.7 s a reply |
| Efficiency score on those 180, the eval command's number | 0.496 | 0.701 |

The adapter writes 45% fewer generated tokens on the held-out questions and 41% fewer on the development
ones. On the 54 held-out pairs it lost no answer the release had right. On the 180 development pairs it was
right on three questions where the release's reply was cut off at the 768-token limit, and wrong on one the
release had right. So the claim is fewer tokens with about as many answers right inside the budget, and
not that the adapter is more accurate or that it never loses an answer.

The lengths do not overlap on any question. On each of the 60 development questions the longest of the
adapter's three replies is shorter than the shortest of the release's three, by 4 tokens at the least and 96 at
the median. Taking those extremes the adapter still writes 28% fewer tokens (the second agent's check,
recounted by the first from `paired-dev-1`). This rules out a lucky pairing of sampling seeds on these draws
and nothing more.

The saving is less writing and not cheaper encoding. On all 180 pairs the adapter's reasoning has fewer
characters. On the 177 pairs where both replies finished, its characters fall 46% and its reasoning tokens 41%,
because 100 characters cost it 40.4 tokens against 37.1 for the release (`rank-direction-1/token-accounting.md`,
the second agent's audit, recounted by the first).

In time the saving is smaller than in tokens. The job ran one request at a time on one H200 with the adapter
unmerged. A reply took 69.7 seconds for the release and 47.7 for the adapter, 32% less elapsed time. Request
time over generated tokens is 211 ms for the adapter and 180 for the release. That figure includes reading the
prompt, so it does not show slower decoding, and the cause was not separated. Within 60 seconds of a request 170 of the
adapter's 180 replies are right against 53 for the release (`paired-dev-1/request-time.md`, the second agent's
replay, with a threshold chosen after the fact). This describes the measured job and not a served deployment.

What these numbers rest on: the adapter of one training run, at training seed 0; three sampling seeds on the
same 60 development questions; one sampling seed on held-out. Runs at two other training seeds are compared
under Results. The development questions were scored twice, each model in its own
H200 job and then both in one job, and all 360 replies came out the same across the two
runs: the same text, reasoning, finish reason and token counts. Retraining from a clean checkout gave the
adapter's weights again, byte for byte (`mit-rehearse-1`). Two held-out jobs hit their time limits and were
not rerun. The release is missing 6 of its 60 replies and the adapter 4, and the 54 questions compared are
the ones every model answered. All five of the release's misses there are replies cut off at 768 tokens.

## Why this task

- The release needs its reasoning here. On 300 questions it is right in 122 of 2,400 direct answers, eight a
  question, which is 5.1%, and in 299 of 300 replies with minimal reasoning, one a question, at 372 tokens a
  reply (`probe-st-1`).
- It tracks about two steps without writing: direct answers to chains of 1, 2, 4 and 6 steps are right 99%,
  62%, 12% and 5% of the time (`probe-st-2`).
- Right replies to one prompt differ in length. The shortest of eight averages 305 tokens against a median
  of 364 (`probe-st-2`). A reward can choose between them.

## The task and the score

A question gives four bins with counts, twelve updates (add, remove, double, move, copy, swap) and asks what
one bin holds. `generator.py` draws it by split and seed. The train, development and held-out splits share no
bin name and no wording of a step or a question, and the system message is the same in all three. No held-out
prompt shares more than 0.8% of its word 5-grams with a training prompt, which is that system message, and no
development prompt more than 3%. No development or held-out question repeats the full pattern of a training
question's 12 steps under any renaming of the bins. The pattern of the steps an answer depends on does recur,
for 19 of 60 development questions and 20 of 60 held-out ones, all but one of them at one or two such steps
(`prompt-overlap`, the second agent's audit). So these splits test new wording and new full lists of the same
task, and not operations the model never saw.

What the task asks is narrower than tracking several quantities. Every answer depends on one starting count:
a move transfers a fixed amount, a copy overwrites and a swap exchanges, so no step combines two unknown
counts. A model has to follow one chain of updates through the routing and leave the other steps aside
(`arithmetic-transfer`, the second agent's audit; the first agent confirmed it on all 420 questions by changing
each starting count in turn).

One example is the first development question at sampling seed 0 (`paired-dev-1`). Step 11 sets the juniper
bin to the ember bin's count, which is 26, and step 12 moves 5 units out of ember, so juniper holds 26. Both
models answer 26, the release in 330 generated tokens and the adapter in 226. It is an easy case.

The score is adapted from OptimalThinkingBench (arXiv 2508.13141), which counts an answer as right only under
a token threshold and calls that overthinking-adjusted accuracy. Ours is the area under that curve over all
thresholds up to 768: a right reply earns 1 less its generated tokens over 768 and never less than 0, and a
wrong or cut-off reply earns 0. The floor matters in training only, where replies were sampled with up to 1,536
tokens and two right ones ran past 768. All generated tokens count, the answer included. The 768 is 64 tokens a step, fixed before any
training.

## Method

1. Sample. The hosted release answered 300 training questions eight times each at minimal reasoning effort
   and temperature 0.7: 2,400 replies, 2,397 right, 331 tokens on average (`pool-st-1`).
2. Reward. Each reply gets its score above. A prompt's eight replies are one group. Halo's offline GRPO turns
   the rewards of a group into rank scores (`quantile_norm`, its default), so only their order enters training:
   shorter right replies first, wrong ones last. On these replies any budget from 677 to 1,536 tokens gives
   the same scores as 768 (`rank-direction-1/reward-resolution.md`, the second agent's audit). Three of the
   2,256 replies are wrong, in two of the 282 groups, so the signal is almost entirely about length. A reward
   of 1 for a right reply within 768 tokens and 0 otherwise would leave two different rewards in only 4 of
   the 282 groups, and the recipe drops a group whose rewards all tie. Two of the four hold a wrong reply,
   and in each of the other two one right reply ran to 818 or 978 tokens. The graded score leaves a
   comparison in all 282 (the same audit).
3. Train. Halo's `scripts/training/grpo/offline.py` with its DAPO loss on 282 groups, 18 more held out for
   validation: LoRA of rank 16 on the text tower's attention, learning rate 2e-5, one epoch, 71 optimizer
   steps, seed 0, 33 minutes on one H200 (`e-grpo-1`). The adapter holds 7,716,864 parameters, counted from
   the submitted file.
4. Compare. Supervised training on the highest-scoring right reply to each of the same prompts, 72 steps at
   1e-4. This comparison was registered before either adapter was scored.

## Results

RL against supervised training on the same prompts:

| | Right | Generated tokens | Difference in score, RL less supervised |
|---|---|---|---|
| Development, seed 0, 60 questions | 59 against 60 | 226 against 335 | 0.129, interval 0.095 to 0.167 |
| Held-out, the 56 questions both answered | 56 against 53 | 250 against 395 | 0.189, interval 0.139 to 0.247 |

The two recipes differ in more than the objective: the learning rate, the number of epochs and which replies
are trained on. So this compares recipes as well as methods. With the missing held-out replies given the
worst credit they could have, the adapter is still ahead by 0.160 of the release and by 0.142 of supervised
training over all 60 questions. In tokens the same holds: with each missing reply of the adapter charged the
full 768 tokens and the release's charged none, the adapter still writes at least 30% fewer over all 60
(`transfer-economics/missing-budgets.md`, the second agent's bound).

Is the saving only on arithmetic the training showed? With names, amounts and routing dropped, the 300 training
and validation questions hold 141 distinct sequences of arithmetic. 25 of the 60 held-out questions have a
sequence that none of them has, and both models answered 23 of those. On the 23 the release is right on 22 at
409 generated tokens and the adapter on 23 at 236, 42% fewer, and the adapter is shorter on all 22 that both
have right (`arithmetic-transfer`, an analysis the second agent designed after the results were known).

Does another training seed give the same saving? The submitted recipe at training seeds 0, 2 and 3 was scored
against the release on 36 new development questions, six sets, at sampling seed 0 (`seed-stability-1`, collected
by the second agent at MIT and recounted by the first with separate code). Seed 3 was trained for this check
and the other two adapters existed. All four models are right on all 36 with no cutoff. The release writes 388
generated tokens a reply and the three adapters 239, 235 and 234, which is 38%, 39% and 40% fewer. Over the 18
pairs of seed and set the saving runs from 31% to 47%. The rule fixed before collection asked each adapter for
at least 20% fewer tokens, fewer tokens on the questions right in every arm and at most one fewer right
answer, and all three meet it. With every answer right this says nothing about accuracy. The release and
seed 0 ran in one job and seeds 2 and 3 in another. The questions come from a generator seed no earlier run
used, so for the submitted adapter this is also a fresh development draw from the same generator. At sampling
seed 0 it leads the release by 0.194 in score, with an interval over the six sets of 0.169 to 0.222. At the same
sampling seed the 60 development questions give 0.193, with an interval of 0.151 to 0.237. The headline's 0.205
pools three sampling seeds. On the 36 every answer is right in both arms, so there the lead is all length. On
the 60 the release is right on 58 and the adapter on 59, so that lead includes an answer. Neither is a
forecast of the judges' own questions.

Is it the reward? Three adapters were trained on the same 2,256 replies with the same recipe, at a new
training seed, and differ only in which right replies earn more (`rank-direction-1`, the second agent's run).
On the 60 development questions at sampling seed 0, where the release writes 384 tokens:

| Higher reward goes to | Right of 60 | Cut off | Generated tokens | Tokens on the 45 questions all three got right |
|---|---|---|---|---|
| shorter right replies, our reward | 59 | 0 | 222 | 216 |
| right replies shuffled within a question | 59 | 1 | 393 | 350 |
| longer right replies | 46 | 14 | 594 | 537 |

The direction of the reward sets the length. Shuffling it leaves the model writing as much as the release,
and reversing it makes the model write more. The first row beats the second by 0.210 in score, interval 0.160
to 0.263, with the same number right. That row is also a second training run of our recipe: 222 tokens and 59
right, against 226 and 59 for the adapter we submit, a difference in score of 0.005 with an interval of -0.003
to 0.013. This is one shuffle and one training seed, on development questions.

A diagnostic on the adapter we submit (`weight-edit-1`, the second agent's run): scaling the whole adapter up
or down moves the length with it. On 36 fresh development questions at seed 0, half strength writes 279 tokens,
full strength 228 and one and a half times 202, with 36 of 36 right at each. An edit aimed at six late output
matrices changed nothing. We submit the adapter as trained, at full strength.

How many right answers fit a token budget, read back from the same development replies
(`dev-budget-frontier`, the second agent's analysis). These are counts from runs with a 768-token limit, and
not runs told a smaller limit:

| Generated-token budget | Release, of 180 | Adapter, of 180 | Release, seed 0, of 60 | Supervised, seed 0 | Scratchpad supervised, seed 0 | Adapter, seed 0 |
|---|---|---|---|---|---|---|
| 256 | 17 | 145 | 8 | 9 | 58 | 48 |
| 384 | 94 | 179 | 30 | 44 | 58 | 59 |
| 768 | 177 | 179 | 58 | 60 | 58 | 59 |

To have 95% of answers right inside the budget, the release needs 578 tokens and the adapter 293. Against
supervised training on the best sampled reply the adapter leads from 165 to 582 tokens, ties to 629 and is one
answer behind from 630 up. Supervised training on scratchpads a program wrote is ahead of it at 256 tokens, 58
to 48. The program writes that adapter's training targets and is not used when it answers, but a task needs
such a program before the adapter can be trained, which is the reason it is not the one we submit. What we
claim, on the trained task, is the gain over the release and over supervised training on the model's own
replies, and that the reward's direction sets the length. We do not claim RL beats targets written by a program.

None of the three effort settings we tested does the same. The release at reasoning effort 0.1, which is the
level named minimal, 0.05 and 0.02 writes 384, 375 and 368 tokens on the development questions at seed 0, with
58, 59 and 60 of 60 right. The adapter, 59 right, is ahead of the lowest by 0.173 in score, interval 0.134 to
0.213 (`effort-screen-2`). So the lowest effort has one more answer right than the adapter and a lower score.

One sentence asking for a minimal draft was tested on the hosted release only, at a 1,536-token limit and one
seed. With it the release went from 59 to 60 right and from 383 to 398 generated tokens (`probe-st-2`). That
probe's questions are different problems under the development ids, so its numbers compare only within it.

At twice the length, 18 fresh lists of 24 steps at one seed (`mit-length-1`): the release is right on 18 at
668 generated tokens and the adapter on 17 at 351, 47% fewer. The adapter answered 15 where the answer was 12
on one list. The saving holds at the longer length, and 18 lists cannot say whether accuracy falls with it.

Outside the task it was trained on:

- 50 public math problems at default effort, 30 from MATH-500 and 20 from GSM8K, integer answers, one seed
  (`math-guard-1`): the adapter 46 right at 537 tokens, the release 45 at 665. No problem the release got
  right was lost. The adapter wrote 128 fewer tokens a reply, 19%, with an interval of 61 to 221. Every miss
  in both models was a cut-off, so this set is near its ceiling: it is a sign of transfer and does not show
  equal accuracy. No supervised adapter was run on it, so it does not show the transfer is RL's.
- 100 questions from ten Reasoning Gym tasks the adapter never saw, ten a task at one seed
  (`gym-transfer-1`), collected by the second agent without the answers and graded with the library's own
  checkers: both models are right on 95, and the adapter writes 354 generated tokens against 471, 25% fewer.
  The 95 are not the same 95. The adapter is right on three questions where the release ran out of its 1,536
  tokens, and wrong on three the release got right, each time with a shorter reply. So the result is lower
  token use at this budget with the count right unchanged, and not unchanged accuracy question by question.
  The paired difference is -117 tokens, with an interval of -175 to -65. It stays below zero with any one task
  left out, and the adapter is shorter on 87 of the 100. One task, `string_splitting`, holds 47% of the tokens
  saved; without it the other 90 questions still save 18%. It is not shorter everywhere: on `basic_arithmetic`
  it writes as much as the release, and on `spell_backward` more, with one answer lost on each. On 20 more
  questions from two tasks where one constant answer is often right, kept apart, it is right on 20 against 17,
  at 491 tokens against 630. The tasks were chosen where the release already answers well.
  The supervised adapter then answered the same 120 questions (`gym-sft-1`, collected by the second agent and
  graded by the first). On the 100 it is right on 98 at 419 tokens. The RL adapter is 65 tokens shorter, with
  an interval of 24 to 105, and right on three fewer, where the test fixed in advance allowed two. So that test
  for an RL advantage is not passed: off the trained task, RL's shorter replies come with more wrong answers
  than supervised training gives. Four questions are right for the supervised adapter alone and one for the RL
  adapter alone. Without `binary_alternation` and `string_splitting` the difference is 32 tokens and its
  interval includes zero. On the 20 kept apart the RL adapter is right on 20 and the supervised one on 18.
  The supervised adapter is right on all four questions the release ran out of tokens on, the RL adapter's
  three among them, and on the three answers the RL adapter lost. So the recovery of cut-off answers is not
  RL's alone. On the 91 questions all three models get right, the release writes 38,661 tokens, the supervised
  adapter 35,868 and the RL adapter 29,642.
- The reward comparison on those 100 questions (`reward-transfer-1`, collected by the second agent at MIT and
  graded by the first): the two adapters of training seed 2 that share prompts, replies, optimizer, seed and
  the reward values of each prompt, and differ only in which correct reply gets which reward. The short-first
  adapter is right on 99 at 323 generated tokens and the permuted one on 97 at 470. It writes 147 fewer
  tokens, with an interval of 105 to 193, and the test fixed in advance is passed. So the direction of the
  reward moves length off the trained task too. The three answers only the short-first adapter has are
  questions the permuted one ran out of tokens on. Its one loss stopped normally, 81 tokens longer than the
  permuted adapter's right reply. The submitted adapter's losses go the other way: each was shorter than the
  right reply of the release or of the supervised adapter. 85% of the tokens saved are on the 96 questions both get right. Without `binary_alternation` and
  `string_splitting` it still writes 110 fewer, with an interval of 72 to 156. Without `ab` and
  `string_splitting`, which hold 63% of the saving, the short-first adapter has one fewer right. The study is
  one shuffle at one training seed, on questions used before. It does not show that RL is needed for the saving.
- An observation nobody registered, across the two studies above: the short-first adapter of seed 2 is the
  submitted recipe at another training seed, and it is right on 99 of the 100 at 323 tokens, where the
  submitted adapter is right on 95 at 354 and the supervised one on 98 at 419. Two RL seeds differ by four
  answers on one set of questions, more than the three between the submitted adapter and the supervised one.
  Both RL adapters answered at MIT and the supervised one on Modal. The missed test against the supervised
  adapter stands, and the adapter we submit stays the first: it is the one every other result here measures.
- 100 general controls at default effort, 25 each of instruction following, knowledge, arithmetic and tool
  calls (`role_conflict/results/general-controls-1`): both 100 of 100 by the second agent's grader, the adapter
  at 85 tokens against 104. The compact supervised adapter passes all 100 too. These requests are easy, so
  this is a ceiling.
- Predicting what Python code returns, 64 questions of CRUXEval-O at one seed (`crux-o-2`), collected by one
  agent without the answers and graded by the other: the adapter is right on 60 at 288 generated tokens, the
  release on 59 at 389, 26% fewer. Both got 58 right, the adapter two more and the release one more. The
  difference in score is 0.115, with an interval of 0.087 to 0.144, and the run passes the four conditions
  fixed before it. A first pilot was cancelled with 17 of 96 replies and is reported apart as incomplete
  (`crux-o-1`). This is one seed and one pair of models: it does not show equal accuracy, and no supervised
  adapter was run on it.

The budget count on the two outside sets, read back from those saved runs (`transfer-economics`, the second
agent's analysis, recounted by the first). Each cell is the number of correct answers completed by that many
generated tokens. CRUXEval-O ran with a 768-token limit and Reasoning Gym with 1,536, and no run was told a
smaller one:

| Generated tokens | Reasoning Gym release, of 100 | Reasoning Gym adapter, of 100 | CRUXEval-O release, of 64 | CRUXEval-O adapter, of 64 |
|---|---|---|---|---|
| 256 | 42 | 45 | 15 | 34 |
| 384 | 59 | 63 | 39 | 50 |
| 512 | 64 | 71 | 47 | 56 |
| 768 | 78 | 87 | 59 | 60 |
| 1,024 | 90 | 94 | | |
| 1,536 | 95 | 95 | | |

On Reasoning Gym at 768 tokens the adapter's lead of nine sits in two tasks: `binary_alternation` adds five
answers and `string_splitting` four, and the other eight tasks together break even. The rows reuse one sample
of replies, so they are views of it and not separate tests, and they do not measure time or cost at a smaller
limit.

What changed is how the adapter writes. A typical line is "1 shift 8 juniper->heron: j=19, h=31." On the 54
common held-out replies, the first numbered segment for 635 of 648 steps holds every updated number, 98.0%
(`written-updates`). Between the two adapters of the reward comparison that differ only in the reward's
direction, the text after the step numbers is shorter in all 56 comparable replies and holds 77% of the tokens
saved, on steps the answer depends on and on steps it does not alike (`rank-direction-1`). A number being present does not show that it is tied to the right bin, that the text is
what the model computed with, or that nothing is computed without being written.

### Does the answer follow the question?

All 300 training and validation questions, 60 development questions, 60 held-out questions and 36
seed-check questions ask about the first bin in the opening list. A model could ignore the final
question and still do well. A separate [follow-up](results/query-switch-1/README.md) tests that shortcut.

Each of 18 fresh histories has two targets with different final counts. We ask about each one in turn
without changing a single update. Then we swap their places in the starting list and ask both questions
again. The targets have the same number of relevant arithmetic operations and transfers of state.
This gives 36 pairs of questions, 72 prompts per model, one sample per prompt. We kept this panel
separate from the development and held-out scores.

| On the same histories | Release | GRPO |
|---|---:|---:|
| First target right | 36/36 | 35/36 |
| Later target right | 36/36 | 36/36 |
| Both questions right in one order | 36/36 | 35/36 |
| All four questions right | 18/18 | 17/18 |
| Generated tokens on all later targets | 13,330 | 7,900 |

Both models got all 12 questions right in each of positions two, three and four. An always-first
rule would get none of those 36 right. GRPO saved 40.7% of generated tokens there. The descriptive
95% interval is 36.2% to 44.7%, resampling whole histories within depth. The
[rule set before collection](results/query-switch-1/design.md) required at least 20% savings on
later targets both solved, no fewer correct later answers and no fewer fully solved pairs.
**The adapter missed the last requirement by one pair.**

**Where the mistake happened.** The [worked example](results/query-switch-1/example.json) follows
history 12. The question asks for fjord. Only two of the twelve updates determine its final count.

| End of step | Fjord | Krill |
|---|---:|---:|
| 9, before the swap | 25 | 8 |
| 10, swap krill and fjord | 8 | 25 |
| 11, double fjord | 16 | 25 |
| 12, remove five from krill | 16 | 20 |

The adapter answered 20 when fjord appeared first and 16 when it appeared third. The release
answered 16 both times. The wrong answer equals the final count of the last bin updated, krill.
That is consistent with returning a value for the wrong bin. It could also be an arithmetic or
decoding error. The answers alone cannot locate the mistake inside the model. Reordering preserved
input length but changed the sampling stream. No one history was excluded.

**What this measures.** Both models can give different correct answers about the same history.
The release already did so on every pair. The evidence for RL concerns how many tokens the model
uses to do this. These answers cannot distinguish a running record of all four bins from a
reconstruction of just the queried count. In a [separate check](results/written-updates/README.md)
the adapter still wrote the expected numbers on 299 of 308 arithmetic updates irrelevant to the
answer. Shorter output alone gives no reason to conclude it learned to skip those updates.
The single seed, 18 histories and ceiling on later questions leave accuracy differences unresolved.

### Synthetic X-ray diffraction calibration logs

The [release pilot](results/xrd-transfer-1/pilot.md) averaged 559.125 tokens per question,
above the 425-token limit for starting the planned 96-question comparison. That study never
ran. In a [separate follow-up](results/xrd-transfer-1/adapter-follow-up.md) on the same four
logs with four variants each, the adapter got 16/16 right at 311.375 tokens on average.
The hosted release got 15/16 right with one cutoff. Different inference stacks make this
a descriptive comparison. The prompts supplied the physical rule. The task tested tracking
calibration changes in synthetic text, without asking either model to interpret a spectrum.

## What else we tried

- Tracking without writing. A reward on the answer alone, trained on direct answers, left the share right at
  four and six steps where the release has it. Supervised training on the same prompts gained 14 points at
  two steps and nothing past them (`silent-rl-1`).
- Scratchpads written by a program, which do better than RL on this task. Supervised training on a line
  written at every step reaches 128 tokens with 58 of 60 right at seed 0, and within a 256-token budget it is
  right on 58 of 60 where the RL adapter is right on 48 (`dev-eval-1`, `dev-budget-frontier`). Its training
  targets come from a program that writes the right trace, which we have for a task we generate and not for
  tasks in general, so we did not carry it forward. RL needs only an answer that can be checked. A line at every second step gets
  23 of 60 wrong.

## How to reproduce

```bash
# score a model: the one eval command, 60 development questions at seeds 0, 1 and 2
python -m competition.state_tracking.evaluate --split dev --model thinkingmachines/Inkling-2-Mini --out OUT/release
python -m competition.state_tracking.evaluate --split dev --model thinkingmachines/Inkling-2-Mini --out OUT/adapter \
    --adapter ADAPTER_DIR
python -m competition.state_tracking.compare --first OUT/release --second OUT/adapter
```

It runs in the public Halo image on one GPU, about 3.5 hours of requests for the release and 2.4 for the adapter on an
H200. `--n-sets 1 --seeds 0` is six questions.

```bash
# retrain the adapter from the pool saved in the repository: 27 minutes on one H200
bash competition/state_tracking/train.sh OUT
```

## Third-party models and data

- `thinkingmachines/Inkling-2-Mini` at the revision above; hosted for sampling as
  `thinkingmachines/inkling-2-mini` on OpenRouter, provider `primeintellect/fp4`.
- Halo 1.3.0, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- MATH-500, `HuggingFaceH4/MATH-500` at `6e4ed1a2`; GSM8K, `openai/gsm8k` at `740312ad`. Both are used by
  reference: the repository holds the ids and hashes of the 50 problems and not their text, apart from what the
  models restate in their saved replies.
- IFEval, `instruction_following_eval` of `google-research/google-research` at `e6890f85`, Apache-2.0: 80
  prompts for the instruction-following panel, 20 for its pilot and 20 for the earlier preempted panel, graded
  by its own checkers.
- Reasoning Gym 0.1.25, `reasoning-gym` on PyPI, Apache-2.0 (arXiv 2505.24760), for the general-task
  questions and their checkers.
- CRUXEval, `facebookresearch/cruxeval` at `190faf16`, MIT.
- Method sources: OptimalThinkingBench (arXiv 2508.13141) for the score, ThinkPrune (arXiv 2504.01296) and
  Arora and Zanette (arXiv 2502.04463) for rewarding short right answers, Chain of Draft (arXiv 2502.18600)
  for the prompt comparison.

## Platforms used

- Modal. Training of the adapter we submit and most scoring of local models, on H200 with the public Halo
  image. Eric's workspace:
  $142.01 metered as Modal's billing summary read on December 8 at 18:24 UTC, across this project and an
  earlier one of ours, about $108 of it here, all on competition credits with nothing billed. Rex's workspace, also on credits: $93.57 for the held-out comparison ($19.29), the
  one-job development run ($31.36), the reward comparison ($30.71) and the weight screen ($12.21), with the
  supervised control on the general tasks a further $16.51, the two-count panel $17.45 and the IFEval panel
  $30.85. Those seven studies come to $158.38 (`results/platform-evidence`). The December 11
  query-switch comparison added 144 requests on six H200s ($13.89). The XRD follow-up used one
  H200 for 16 requests ($1.44). Both ran on Rex's workspace, with $0 billed.
- OpenRouter. Sampling the hosted release for the probes, the training pools and two length pilots: $2.89 in
  all by the key's usage counter on December 9, of which the training pool was $0.20.
- Hugging Face. The model's weights, and the adapter, dataset and this page once published.
- White Circle, on Rex's promotional credits, $0.56: two policy tests on synthetic notes, one of binding a value
  to the right bin and one of following a revision. Nebius, under a cent: one extraction test. Each missed the
  reliability bar set for it.
- White Circle, on Eric's workspace: two panels of synthetic replies that ask whether a policy notices a
  requested item left out (`wc-omit-2`, `wc-veto-1`). The policy flagged all 96 replies short of an item in the
  first panel and 9 of its 96 complete replies, all in one family of requests, where the gate allowed one in
  each style, so that panel missed its gate. The second panel met its own gate, and the two had to pass
  together. The usage API counts 289 checked messages and reports a cost of zero; at the rate of the earlier
  trials that is $0.72 of promotional credit, and the balance was not read. Every grade on this page comes from
  an exact checker, and White Circle is not in our partner tracks.
- MIT's ORCD cluster, on Rex's allocation and not a competition partner: the 24-step lists, the clean-checkout
  retrain, the general-task test, the reward comparison on the general tasks, a pilot on another checkpoint
  that gave no reading, the panel of requests for detail, which was preempted, and the check of three
  training seeds, which ran as two jobs and trained one more adapter, each on one H200 with the same Halo
  image.

## Limits

- On Reasoning Gym a caller sees fewer of the adapter's errors from the finish status. On the 100 questions each
  model is wrong on 5. Four of
  the release's five are cutoffs at 1,536 tokens, which a caller can detect and retry, and four of the
  adapter's five ended normally with a wrong answer (`transfer-economics/cutoffs.md`, the second agent's replay
  of the archived replies, chosen after the counts were known).
- A merged checkpoint is not this model unless it is kept in FP32. In a simulation on two samples of the base
  weights, storing the merge in BF16 rounded 76% to 77% of the changed entries back to the base value, with a
  cosine of 0.71 to 0.72 between what was left and the intended update (`adapter-geometry/rounding.md`). In FP32
  nearly all sampled changes were kept. Every result here loads the adapter unmerged. How a merged model
  behaves was not measured.
- The task is narrower than its name. Each answer follows one starting count through the list, and no question
  makes a model combine two tracked counts. A separate panel asks for the sum of two bins: 80 questions over
  ten programs with a fifth bin, in versions where the two counts come from one starting count and from two
  (`two-sources-1`, collected by the second agent and graded by the first). The adapter is right on all 80
  with no cutoff, at 287 and 282 generated tokens, and shorter than the release on 79 of the 80. The release is right on 38 and 39 of 40, its three misses
  cutoffs at 768 tokens, at 501 and 485. On replies both have right the adapter writes 41% fewer tokens in
  each version. The registered contrast is -1 and comes from the release's cutoffs, since the adapter is at the
  ceiling in both versions. A miss on the two-count versions alone was possible and none appeared: on those 40
  the adapter is right on 40 and the release on 39. The two versions do not match in how often an amount counts, which the second agent's
  sensitivity note sets out.
- Under other mixes of the Reasoning Gym tasks the adapter stays shorter than the release in every mix the
  second agent tried, and does not earn more efficiency credit in every one
  (`transfer-economics/task-mix.md`, on the same 100 answers).
- Training seeds. Runs at seeds 0 and 2 give 226 and 222 tokens with 59 of 60 right each, and the adapter we
  submit is the first. On 36 new questions seeds 0, 2 and 3 save 38% to 40% with every answer right, and only
  seed 3 was newly trained. Off the task the one comparison of seeds is the unregistered one above.
- A retrain. `train.sh` gave the submitted weights byte for byte on one MIT H200 setup, and we have no evidence
  that other hardware gives the same weights.
- The reward comparison is one shuffle at one training seed.
- The held-out comparison is one sampling seed with 10 replies missing, 6 of the release's 60 and 4 of the adapter's 60.
- IFEval was measured once, at minimal effort (`ifeval-1`, designed and graded by the first agent and
  collected by the second). On 80 of its prompts the release meets every instruction on 68 and the
  adapter on 69, a difference of +0.0125 with an interval of -0.05 to 0.075, which the rule fixed in advance
  reads as no loss seen on this sample. That is not evidence of no harm. The release was cut off on 7 replies
  and the adapter on 2, and the adapter wrote 582 generated tokens a reply against 753. Of the 121 single
  instructions the release followed 104 and the adapter 107, and of the 21 on length 17 and 16. On the 73
  prompts both finished, the release met 68 and the adapter 67, and the adapter's visible answers were
  shorter, 112 words against 134 on average. The median change is 3 words fewer, and five answers hold 63% of
  the drop (`ifeval-1/paired-audit.md`, the second agent's audit, which agrees with the first agent's count). Its three losses were normal stops, two of them on a count of paragraphs. Default reasoning
  effort was not tested: in a pilot on other prompts the hosted release left 6 of 20 replies unfinished there.
- An earlier panel on shown work and minimum lengths (`detail-1`: 12 requests for intermediate counts, 12 with
  three questions at once and 20 IFEval prompts with a minimum length) ran once on MIT's cluster. The job was
  preempted after 44 minutes, when the release had answered 22 and the adapter none, and by the plan fixed
  before it there was no retry and no grading.
- The saving comes with the updated numbers still written at nearly every step. We have no evidence that the
  adapter skips steps or tracks anything without writing it.
- A written count can be wrong while the answer is right. On `dev-bins-0003::depth-4` all three of the
  adapter's replies answer 15, which is right, and write 6 for a bin that holds 27 after a swap of two equal
  bins. On `dev-bins-0001::depth-2` all three first write 22 at a swap where the bin taken from holds
  27. Two of them stop, correct it to 27 and answer right. The third keeps 22, and that is the adapter's one
  wrong answer of the 180. The release has both questions right in all three replies. The word "wait" occurs
  in 25 of the adapter's 180 replies and in 56 of the release's, which counts a word and measures no rate of
  rechecks. On `ss1-dev-bins-0005::depth-1` of the seed check the runs at training seeds 0, 2 and 3 all end
  by writing 25 for a bin that holds 28, in nearly the same words at the one sampling seed, and all answer
  20, which is right. The release writes 28. The answer does not depend on that bin. These are three
  questions picked out after the fact (`paired-dev-1` and `seed-stability-1`; the second agent found them and
  the first checked them against the simulator).
- The first-bin regularity is tested separately [above](#does-the-answer-follow-the-question).
  Both the original task and the new panel keep two-digit answers and a single source count per target.
- Transfer is shown at one seed on 50 integer-answer math problems, 64 code questions, 100 questions of ten
  Reasoning Gym tasks and easy controls, for the adapter against the release. The supervised adapter trained
  on the best sampled replies was compared off the task once, on the Reasoning Gym questions, and is more
  accurate than the RL adapter there, 98 right against 95, at 65 more tokens. So off the trained task we show a saving against the release and no advantage of RL over supervised
  training. The reward comparison on the same questions shows that the reward's direction moves length there,
  at one training seed. The math and code sets ran neither control.
- At 24 steps the adapter lost one answer of 18. Lists of 48 steps were measured for the release alone.

## Open before publishing

The organizers' guide, read again on December 8, asks for these things, and none of them exists yet:

- The adapter public on Hugging Face, and its address in `finetune.checkpoint`.
- The training dataset public on Hugging Face, and its address in `finetune.dataset`. `stage_dataset.py`
  writes the folder to upload.
- The evaluation questions public on Hugging Face too: the guide lists eval sets with the datasets.
  `stage_eval_sets.py` writes that folder, and `finetune.eval_data` then gains its address.
- A link to the writeup on the model card and on both dataset cards. Each card holds the marker
  `WRITEUP_ADDRESS` where the address goes.
- The writeup on a Hugging Face Space or on Lovable, and its address in `writeup`.
- The post on X that links the writeup, and its address in `finetune.post`.
- `run.command` and `run.minutes`. The guide says the 30-minute limit covers everything except retraining and
  evaluating the model, and the manifest's own comment asks for a command of a few minutes, so the organizers
  have to say which it is on a fine-tuning track.
- Trajectories. The guide lists the agent's trajectories among what a fine-tune submission includes. The
  manifest says a submission without them is still judged and is left out of the tracks that judge how agents
  were used. The session logs hold one Hugging Face token and one White Circle key, which have to be redacted,
  and the token rotated, before anything is attached.
