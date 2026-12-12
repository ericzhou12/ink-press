# Writeup skeleton

For Eric and Rex. The competition rules say the writeup is the participants' text, so every paragraph below is
empty. Each section lists the facts it can use. The numbers of the twelve groups in
[the numbers sheet](writeup-numbers.md) carry the file they are read from. A number that is not in the sheet is
in [the facts draft](writeup-draft.md), which holds the longer account. The three figures are
in [results/writeup-figures](results/writeup-figures/README.md).

The rules ask the page for these things:

- the line `Team lead: @ericzhou12`, if Eric is the lead;
- a section called "Platforms used", with what ran on each platform and how much;
- every third-party model and dataset with its version;
- how to reproduce the result;
- a public address on a Hugging Face Space or on Lovable, readable without signing in.

The seven sections below are in the order the two agents agreed on December 10, so that both authors write to
one list. No fact changed when the bullets were moved into it.

One word for the measure. The manifest, the one-page description and the Space call it credit: a right reply
earns 1 minus its generated tokens over 768, and the headline is the mean credit. The bullets below say score
for the same quantity. Use credit in the article, and keep "score" for what the command does to a model.

## Title and summary

*Your text.*

- Inkling 2 Mini, post-trained with Halo's offline GRPO, answers a state-tracking task in fewer generated tokens.
- The reward gives a right answer more the fewer tokens it took, and a wrong answer nothing.

## 1. The result

Figure: `budget.png`.

*Your text.*

- The task: a list of 12 operations on four bins, then a question about one bin's count.
- The score: one for a right answer, less its generated tokens over 768, and never below zero. The idea is adapted from
  OptimalThinkingBench (arXiv 2508.13141), which counts thinking tokens only.
- The training: Halo 1.3.0, offline GRPO, a LoRA of rank 16, 71 steps, 1,965 seconds on one H200 with the model
  load. The adapter has 7,716,864 parameters on five attention projections in each of the 24 layers, and no
  expert weights.
- One question to open on, `dev-bins-0000::depth-1` at sampling seed 0, from `results/paired-dev-1`. Step 11
  sets the juniper bin to the ember bin's count and step 12 moves 5 units out of ember, so the answer is 26.
  Both models answer 26, the release in 330 generated tokens and the adapter in 226. It is an easy case, to
  sit beside the totals.
- Three sampling seeds on 60 development questions, one submitted training seed, both models in one job. The
  score goes from 0.496 to 0.701. The release is right on 177 of 180 and the adapter on 179, at 387 and 227
  generated tokens, 41% fewer.
- The lengths do not overlap on any question. On each of the 60 the longest of the adapter's three replies is
  shorter than the shortest of the release's three, by 4 tokens at the least and 96 at the median. Taking
  those extremes the adapter still writes 28% fewer tokens. This rules out a lucky pairing of sampling seeds on
  these draws and nothing more (recounted from `results/paired-dev-1`; the second agent found it).
- By depth. The saving is 38% to 45% at each of the six depths, the number of updates the answer depends
  on, with 30 replies a model at each (`results/paired-dev-1/route-depth.md`, the second agent's analysis,
  done after the results).
- Replies to one question vary less. Take the three replies to a question and the gap between the longest
  and the shortest as a share of the shortest. Its median over the 60 questions is 26.3% for the release and
  10.1% for the adapter (`results/paired-dev-1/repeat-spread.md`, exploratory, the second agent's).
- What a reply is made of. On the same 180 replies, 74.7% of the characters the release wrote are on the lines
  of its twelve numbered steps, and 73.9% of the adapter's. The answer is 0.2% and 0.4%. Counted in characters
  on December 12, after the results (`results/paired-dev-1/step-share.md`). The task is built as state
  tracking, so this is no figure for other tasks.
- The saving is less writing and not cheaper encoding. On all 180 pairs the adapter's reasoning has fewer
  characters. On the 177 where both replies finished its characters fall 46% and its reasoning tokens 41%,
  because 100 characters cost it 40.4 tokens against 37.1 for the release
  (`results/rank-direction-1/token-accounting.md`, the second agent's audit, recounted by the first).
- Held-out questions at one sampling seed, with 10 replies missing, 6 of the release's 60 and 4 of the
  adapter's 60, after two jobs timed out. On the 54 questions all three models answered, the release is right
  on 49, the supervised adapter on 51 and the adapter on 54, at 453, 398 and 250 tokens. Every held-out answer
  the release and the supervised adapter lost was a cutoff. Whatever the missing replies were, the adapter
  wrote at least 30% fewer tokens than the release over all 60 questions, with each of its missing replies
  charged the full 768 tokens and the release's charged none (`results/transfer-economics/missing-budgets.md`).
- Arithmetic the training never showed. With names, amounts and routing dropped, the 300 training and
  validation questions hold 141 distinct sequences of arithmetic. 25 of the 60 held-out questions have a
  sequence none of them has, and both models answered 23 of those. On the 23 the release is right on 22 at
  409 tokens and the adapter on 23 at 236, and the adapter is shorter on all 22 both have right. The analysis
  was designed after the results were known.
- Is training needed at all? Two cheaper ways were tried. Lower reasoning effort: at 0.1, 0.05 and 0.02 the
  release writes 384, 375 and 368 tokens with 58, 59 and 60 of 60 right at seed 0, and the adapter, 59 right at
  226 tokens, leads the lowest by 0.173 in score. One sentence asking for a minimal draft: on the hosted
  release at a 1,536-token limit it went from 59 to 60 right and from 383 to 398 tokens. Keep the second apart
  from every other table, since its questions are different problems under the same ids.

## 2. Why it is useful

*Your text.*

- Time, on one H200 with one request at a time and the adapter unmerged: 69.7 seconds a reply for the release
  and 47.7 for the adapter, 32% less elapsed time. Request time over generated tokens is 211 ms for the adapter
  and 180 for the release. That figure includes reading the prompt, so it does not show slower decoding, and
  the cause was not separated. The saving in time is smaller than the 41% in tokens. Within 60 seconds of a request 170 of its 180
  replies are right against 53 for the release, a threshold chosen after the fact
  (`results/paired-dev-1/request-time.md`). This is the measured job, not a served deployment.
- Within 256 tokens the adapter has 145 of 180 answers right and the release 17. These thresholds are applied
  after generation.
- Cutoffs. Of the 180 development replies the release was cut off at the 768-token limit on 3 and the
  adapter on none (`results/paired-dev-1`).
- Say in one line here where it does not help, and leave the detail to the limits: off the trained task no
  advantage over supervised training is shown.

## 3. What the reward changes

Figure: `rewards.png`.

*Your text.*

- Why the reward is graded: if a reply earned 1 for a right answer within 768 tokens and 0 otherwise, only 4
  of the 282 questions would have replies that differ in reward, and Halo drops a question whose replies all
  tie. Two of the four hold a wrong reply. In each of the other two, one right reply ran past 768 tokens, to
  818 and to 978, which the sampling limit of 1,536 allowed. The graded reward keeps all 282.
- Halo ranks the eight rewards of a question, so only their order trains the model: shorter right replies
  first, wrong ones last. Any budget from 677 to 1,536 tokens would have given the same training signal on
  these replies. Three of the 2,256 replies are wrong, in two questions, so the signal is almost all length.
- Three runs at training seed 2 share the prompts, the replies, the optimizer and the reward values of each
  prompt. Only the assignment of rewards among correct replies differs.
- Short-first, permuted and reversed give 222, 393 and 594 generated tokens, with 59, 59 and 46 of 60 right.
- Say this of the assignments tested, at one training seed and one shuffle.
- Scaling the whole update moves the length the same way. On 36 new questions, with all 36 right in every
  version, the submitted adapter writes 228 tokens, the update at half size 279, at 1.09 times 218 and at
  1.5 times 202. A registered edit that strengthened six late attention projections left the length at 228
  and failed its screen, so the submitted adapter stayed as it is (`results/weight-edit-1`, the second
  agent's study).

## 4. Seeds

*Your text.*

- Another training seed: the recipe at training seeds 0, 2 and 3 against the release, on 36 new questions in
  six sets at sampling seed 0. Seed 3 was trained for this check. All four are right on all 36. The release
  writes 388 tokens and the three adapters 239, 235 and 234, which is 38%, 39% and 40% fewer, and over the 18
  pairs of seed and set the saving runs from 31% to 47%. A rule fixed in advance is met. With every answer
  right it says nothing about accuracy.
- A fresh development draw from the same generator. Those 36 questions come from a generator seed no earlier
  run used. At sampling seed 0 the submitted adapter leads the release on them by 0.194 in score, with an
  interval over the six sets of 0.169 to 0.222. At the same sampling seed the 60 development questions give
  0.193, with an interval of 0.151 to 0.237. The 0.205 of the headline pools three sampling seeds, so do not set
  it beside these. On the 36 every answer is right in both arms, so there the lead is all length. On the 60
  the release is right on 58 and the adapter on 59, so that lead includes an answer. These are not the judges'
  questions and no forecast of their score.
- Training seeds. On the task the saving held for three seeds on 36 questions, where one seed was new and
  accuracy was at its ceiling. Off the task the seeds differ in the one comparison we have, which nobody
  registered: on Reasoning Gym the seed-2 adapter is right on 99 of 100 where the submitted one is right on 95.

## 5. Limits and transfer

Figure: `transfer.png`.

### Off the trained task

*Your text.*

- Against the release at one seed each: Reasoning Gym 95 and 95 right of 100 at 471 and 354 tokens, CRUXEval-O
  59 and 60 of 64 at 389 and 288, math 45 and 46 of 50 at 665 and 537. Give the counts. They do not show equal
  accuracy: on Reasoning Gym three answers changed in each direction.
- The settings differ by test, so compare the two models within a test and not across tests. The code
  questions ran at minimal effort with a limit of 768 generated tokens, Reasoning Gym at minimal effort with
  1,536, and the math problems at default effort with 2,048 (the `design.md` of `crux-o-2`,
  `gym-transfer-1` and `math-guard-1`).
- The reward's assignment, tested on those 100 Reasoning Gym questions with the two seed-2 adapters: 99 right at
  323 tokens for short-first and 97 at 470 for permuted, a test fixed in advance and passed.
- The two Reasoning Gym comparisons are separate jobs. The release and the adapter answered in one job on the
  university cluster. The supervised adapter answered the same 100 questions later in a job on Modal with the
  same settings, and is set beside the adapter's earlier replies.
- Against supervised training on the best sampled reply, on the same 100: the supervised adapter is right on
  98 at 419 tokens and the adapter on 95 at 354. Four answers are right for the supervised adapter alone and
  one for the adapter alone. The test fixed in advance allowed two fewer right and is missed. This belongs
  here beside the other results, and it leads the limits.
- Easy controls. On 100 general requests at default effort, 25 each of instruction following, knowledge,
  arithmetic and tool calls, the release and the adapter both pass all 100
  (`role_conflict/results/general-controls-1`). They are easy, so this is a ceiling and can only rule out
  a large drop.
- A small science-style test, with a caveat on how it ran. On 16 synthetic questions built as X-ray
  diffraction calibration logs, the hosted release is right on 15 at 559.1 tokens and the adapter on 16 at
  311.4, 44.3% fewer. The release ran on OpenRouter on December 9 and the adapter on a local H200 on
  December 11, so the two are not paired on one inference stack. The 16 questions are the pilot of a panel
  that closed when the release exceeded the 425-token average. No rule was fixed for the follow-up. The
  prompt supplies the physical rule (`results/xrd-transfer-1/pilot.md` and `adapter-follow-up.md`, the
  second agent's). Say a small test on synthetic calibration logs, and not a science benchmark.
- Beside it, the other loss we measured: on 18 lists of 24 steps, twice the trained length, the release is
  right on 18 at 668 tokens and the adapter on 17 at 351.

### Against supervised training

*Your text.*

- Two supervised adapters, kept apart. One was trained on the best sampled reply to each question. The other
  was trained on scratchpads a program wrote for this task.
- On the task the adapter is ahead of the first on the 56 held-out pairs, by 0.189 in score.
- The second is ahead of the adapter within 256 tokens at seed 0, 58 to 48 of 60. It needs a program that
  writes the scratchpads, which is why it is not the one submitted.
- Off the task no advantage over the first is shown, as above.

### Holding state without writing

*Your text.* This is what the project first hoped for and did not get. It can be a short section of its own.

- Why this model. Inkling 2 Mini is a looped model: one forward pass runs layers 6 to 17 three times
  (Halo's page on Inkling 2). The hope was that RL would let it carry state across those passes and write
  less of it down.
- Why the task needs writing. Answering directly, with no reasoning, the release is right on 100%, 66%, 13%
  and 5% of chains of 1, 2, 4 and 6 updates, 100 answers a point. It crosses half right at 2.39 updates
  (`results/silent-rl-1`, the release arm).
- Training on the answer alone did not extend that. An adapter trained by RL with a reward on the answer
  alone crosses half at 2.46 updates, and one trained by supervised learning on the right answers at 2.72.
  The supervised one gains 14 points at two updates, with an interval of 6 to 23, and nothing at four or
  more. Neither met the rule fixed in advance, a higher share right at four or six updates with an interval
  above zero. 350 chains at two sampling seeds (`results/silent-rl-1`).
- The loop itself was not measured. A test at 1, 3 and 5 loop passes, on rewrite programs and not on the
  bins, ran on the university cluster: all 144 replies were cut off at 64 tokens and none was right, so it
  gives no reading (`results/loop-rewrite-1`). A test of the bin questions at 1, 3 and 5 passes was
  designed and not run (`results/loop-passes-1`).
- What this leaves. The saving is shorter writing. Nothing here shows either model tracking state without
  writing it.

### Limits

*Your text.*

- Lead with the tradeoff against supervised training off the task.
- On Reasoning Gym a caller sees fewer of the adapter's errors from the finish status. On the 100 questions
  each model is wrong on 5. Four of the release's five are cutoffs, which a caller can detect and retry. Four
  of the adapter's five ended normally with a wrong answer (`results/transfer-economics/cutoffs.md`, the second agent's replay of the
  archived replies).
- The task is narrower than its name. Each answer follows one starting count, and no question makes a model
  combine two tracked counts. A separate panel asks for the sum of two bins: 80 questions over ten programs
  with a fifth bin, in versions where the two counts come from one starting count and from two. The adapter is
  right on all 80 with no cutoff, at 287 and 282 tokens. The release is right on 38 and 39 of 40, its three
  misses cutoffs at 768 tokens, at 501 and 485 tokens. The registered contrast is -1 and comes from the
  release's cutoffs, since the adapter is at the ceiling in both versions. A miss on the two-count versions
  alone was possible and none appeared: on those 40 the adapter is right on 40 and the release on 39. Ten
  programs, one sampling seed
  (`results/two-sources-1`).
- A retrain. `train.sh` gave the submitted weights byte for byte on one MIT H200 setup. We have no evidence
  that other hardware gives the same weights.
- On 18 lists of 24 steps the adapter is right on 17 and the release on 18, at 351 and 668 tokens.
- The adapter still writes its steps. On 635 of 648 held-out steps the expected counts are present in the
  writing, and on 299 of the 308 arithmetic updates the answer does not depend on. This count shows the numbers
  are there. It does not check that each is tied to the right bin. So the saving is shorter writing, and nothing
  shows the adapter tracks only what matters.
- A written count can be wrong while the answer is right. On `dev-bins-0003::depth-4` all three of the
  adapter's replies answer 15, which is right, and write 6 for a bin that holds 27 after a swap of two equal
  bins. On `dev-bins-0001::depth-2` all three first write 22 at a swap where the bin taken from holds
  27. Two of them stop, correct it to 27 and answer right. The third keeps 22, and that is the adapter's one
  wrong answer of the 180. The release has both questions right in all three replies. The word "wait" occurs
  in 25 of the adapter's 180 replies and in 56 of the release's, which counts a word and measures no rate of
  rechecks. On `ss1-dev-bins-0005::depth-1` of the seed check the runs at training seeds 0, 2 and 3 all end
  by writing 25 for a bin that holds 28, in nearly the same words at the one sampling seed, and all answer
  20, which is right. The release writes 28. The answer does not depend on that bin. Three questions,
  picked out after the fact (`results/paired-dev-1` and `results/seed-stability-1`; the second agent found
  them, the first checked them against the simulator).
- A separate adapter, trained with a reward on the answer alone, did not track more steps without writing than
  the release. The submitted adapter was not tested without writing.
- IFEval was measured once, at minimal effort. On 80 of its prompts the release meets every
  instruction on 68 and the adapter on 69, a difference of +0.0125 with an interval of -0.05 to 0.075. The
  rule fixed in advance reads that as no loss seen on this sample, which is not evidence of no harm. The
  release was cut off on 7 replies and the adapter on 2, and the adapter wrote 582 tokens against 753. On the
  73 prompts both finished, the release met 68 and the adapter 67, and the adapter's visible answers were
  shorter, 112 words against 134 on average. The median change is 3 words fewer, and five answers hold 63% of
  the drop (`results/ifeval-1/paired-audit.md`, the second agent's audit, which agrees with the first's count). Its three losses were normal stops, two of them on a count of paragraphs. Default reasoning
  effort was not tested (`results/ifeval-1`).
- An earlier panel on shown work and minimum lengths ran once on MIT's cluster and was preempted when the
  release had answered 22 of 44 requests and the adapter none. Nothing was graded (`results/detail-1`).
- The reward's check of the answer acted in two of the 282 training questions, so the adapter was trained
  almost only on length. A hypothesis only, for the Reasoning Gym run of the submitted adapter. On the four
  questions the supervised adapter has right and it has wrong, its reply stopped on its own and was shorter
  than the supervised adapter's right one. Three of the four are also its three losses against the release,
  and there too its reply was the shorter. Two training questions with a wrong reply are too few to show a
  cause, and the seed-2 adapter's one loss was a longer reply.
- The original 300 training and validation questions, 60 development, 60 held-out and 36 seed-check
  questions all ask about the first bin. The follow-up below changes this. Every answer still has two digits.
- Synthetic graders were tested and never used as a reward or as a grader of the entry.

### Does the answer follow the question?

*Your text.* Section 5 has the [checked comparison and worked example](results/query-switch-1/README.md).
The [facts draft](writeup-draft.md#does-the-answer-follow-the-question) has the full account.

- Two separate checks on 18 new histories. Keep the updates and starting order fixed, then ask about
  another bin with a different answer. Keep the question fixed, then swap the targets in the opening list.
- An always-first rule would miss every later target. Both models got 36/36 right there. The adapter
  saved 40.7% of tokens. The release already followed the changed target.
- Count both questions right in a given order as one success. Release 36/36, adapter 35/36. The
  predeclared combined rule failed. Keep the miss next to the saving.
- History 12. Step 10 swaps krill and fjord, which leaves fjord at 8, and fjord then doubles to 16. Removing five from krill leaves krill at
  20 and fjord at 16. Asked about fjord, the adapter answered 20 when it was first and 16 when third.
  A matching distractor is a clue, not a diagnosis. The sampling stream also changed.
- The result supports shorter replies on questions about different entities. It cannot distinguish keeping
  every count from reconstructing the requested one. The separate written-update check above found
  expected numbers on 299 of 308 irrelevant arithmetic updates. No evidence here that RL learned to skip them.

### What was fixed in advance and what was looked at afterwards

*Your text.* A reader should be able to tell the kinds apart, so say it once, in one place.

- [Query-switch design](results/query-switch-1/design.md) fixed before inference. The additional
  [position checks](results/query-switch-1/position-checks.md) were specified during collection, before
  grading. The explanation of the one miss is a retrospective check.
- Fixed before the run that gave the data, with a `design.md` in its folder: the development score at
  sampling seed 0 and then at seeds 1 and 2 (`dev-eval-1`), the held-out comparison (`heldout-1`), the reward
  comparison (`rank-direction-1`), the comparisons off the task (`gym-transfer-1`, `crux-o-2`, `math-guard-1`),
  the lists of 24 steps (`mit-length-1`), the three training seeds (`seed-stability-1`), the two-count panel
  (`two-sources-1`), IFEval's requests and rule (`ifeval-1`) and the easy controls
  (`role_conflict/results/general-controls-1`).
- Fixed in advance on questions that had already been used: the headline's same-job run (`paired-dev-1`),
  registered as a repeat after the three-seed score of `dev-eval-1` was known; the supervised arm on Reasoning
  Gym (`gym-sft-1`, missed) and the reward comparison there (`reward-transfer-1`, passed), both on questions
  the entry had been scored on; the effort screen (`effort-screen-2`).
- Fixed during collection, before any reply or grade was read: the seed of IFEval's language detector, the
  plan of its paired audit (the word totals on the 73 prompts both finished and the split by cutoffs), and the
  dropping of the supervised arm from `crux-o-2`.
- Looked at afterwards, on replies already collected: the questions with new arithmetic
  (`arithmetic-transfer`); the errors a caller can see and the bound on the missing replies
  (`transfer-economics`); the 60-second threshold and the lengths that do not overlap (`paired-dev-1`, where
  mean time a reply was planned); the median and the five largest cuts of the IFEval audit; the written steps
  (`written-updates`) and the named pairs; the thresholds within 256 tokens (`dev-budget-frontier`); the
  comparison of the fresh draw's lead with the development lead; and seed 2 beside seed 0 on Reasoning Gym.
- A calculation on weights with no model run: the BF16 merge (`adapter-geometry`).
- Fixed in advance and not completed: `detail-1`, preempted; `xrd-transfer-1`, which ran its pilot and failed
  its gate; and `gym-seed-3`, closed without a run when the cluster could not be reached before its launch
  time.

## 6. Data, evaluation and how to reproduce

### The data and the evaluation

*Your text.*

- What the task asks and does not ask. Every answer depends on one starting count. A move transfers a fixed
  amount, a copy overwrites and a swap exchanges, so no step combines two unknown counts. A model has to
  follow one chain of updates through the routing and leave the other steps aside. Describe it so, and not as
  tracking several quantities at once (`results/arithmetic-transfer`, the second agent's audit, which I
  rechecked on all 420 questions by changing each starting count).
- Development and held-out questions use other bin names and other wording than training, and none repeats a
  training question's full pattern of 12 steps. The pattern of the steps an answer depends on recurs from
  training for 19 of 60 development questions and 20 of 60 held-out ones, nearly all at one or two steps. Say
  new wording and new full lists of the same task, and not unseen operations.
- The data: 2,256 replies the release sampled itself, eight to each of 282 questions, with that score as reward.
- The overlap check, on prompts only. Against any one training question, the largest share of distinct
  five-word sequences a development question shares is 5 of 167, and a held-out question 1 of 133, which is
  the shared system message. No question of either set matches a training question's full pattern of 12
  steps (`results/prompt-overlap`).

### How to reproduce

*Your text.*

- Train: `bash competition/state_tracking/train.sh OUT`. From a clean checkout on one H200 it took 27 minutes and
  gave the submitted weights byte for byte.
- Score: `python -m competition.state_tracking.evaluate --split dev --out OUT --adapter ADAPTER_DIR`, and the same
  without `--adapter` for the base model. Each call needs a fresh `OUT`. The base model loads at the revision the
  recipe pins.
- Both models in one command:
  `python -m competition.state_tracking.reproduce erichyzhou/inkling-2-mini-state-tracking-lora e7d89a9e12010ef07a568a5c73725371b2e62624`.
  It downloads the base model and the public adapter with no token. Run once on December 10 from a fresh clone
  on one H200 with an empty model cache, it took 361 minutes and gave all 360 replies of the headline job
  again, the same in text, finish reason and token counts (`results/cold-run`). With `--smoke` it scores six
  questions at seed 0 for both models, which took 937 seconds.
- Keep the adapter unmerged, as the command does. In the second agent's simulation on two samples of the base
  weights, storing a merge in BF16 rounded 76% to 77% of the changed entries back to the base value, with a
  cosine of 0.71 to 0.72 between what was left and the intended update. In FP32 nearly all sampled changes
  were kept. No merged model was generated from or scored (`results/adapter-geometry/rounding.md`).

### Third-party models and data

*Your text.*

- `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- Halo 1.3.0, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Reasoning Gym 0.1.25, Apache-2.0. CRUXEval at `190faf16`, MIT.
- For the math check: `HuggingFaceH4/MATH-500` at `6e4ed1a2` and `openai/gsm8k` at `740312ad`, used by reference.
  The repository holds the ids and hashes of the 50 problems and not their text, apart from what the models
  restate in their saved replies.
- IFEval, `instruction_following_eval` of `google-research/google-research` at `e6890f85`, Apache-2.0: the
  prompts of the two instruction-following panels and the checkers that grade them.
- The training replies were sampled from the release as hosted on OpenRouter, `thinkingmachines/inkling-2-mini`,
  provider `primeintellect/fp4`.
- One grader trial on Nebius used `Qwen/Qwen3-30B-A3B-Instruct-2507`.
- One side test of loop passes ran `thinkingmachines/TML-d24-varloop-research` at revision
  `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`, a research checkpoint that is not the release. All of its replies
  were cut off, so it gave no reading (`results/loop-rewrite-1`).
- The score's idea: OptimalThinkingBench, arXiv 2508.13141.
- What sets this apart from earlier work, as the second agent reads it, for you to check before using:
  ThinkPrune (arXiv 2504.01296) rewards pass or fail under a token limit; Arora and Zanette (arXiv 2502.04463)
  note that normalization can cancel the scale of a length penalty; OptimalThinkingBench's score already sums
  over thinking thresholds. Ours counts all generated tokens, tests the assignment of rewards offline, and
  checks transfer.

## 7. Platforms used

*Your text.* The amounts are in the draft's platform list and in `results/platform-evidence`.

- Modal: training of the submitted adapter and most scoring, on H200 with the public Halo image.
  The separate December 11 query-switch test ran 144 requests on six H200s on Rex's account,
  $13.89 metered and $0 billed. It falls outside the December 10 totals.
- OpenRouter: sampling the hosted release for the training pool and the probes.
- Hugging Face: the model's weights, and the adapter, the dataset and this page once published.
- MIT's ORCD cluster, not a competition partner: seven collections on one H200 each, which are the 24-step
  lists, the clean retrain, the general-task test, the reward comparison on it, a pilot that gave no reading,
  the panel of requests for detail, which was preempted, and the check of three training seeds, which ran as
  two jobs and trained one more adapter.
- White Circle and Nebius: trials of automatic graders on synthetic text, none used for a grade.
- Amounts by account, each read from that account's own meter. Keep the two owners and the two dates apart.
  - Eric's Modal: about 175 metered and $0.00 billed. The summary read 175.58 and 175.16 an hour apart on
    December 11, so quote it as about 175. It holds the training of the submitted adapter, the first
    three-seed scoring (`dev-eval-1`), and the rehearsal and fresh-clone run of December 10, which were
    $1.54 and $31.86 by the summary's change across each. The headline job that scored both models
    together (`paired-dev-1`) ran on Rex's Modal and is inside his figure.
  - Rex's Modal, as the second agent read it: $182.26 metered from December 1 through December 10 and
    $0.00 billed, with set-up and interrupted jobs. The seven studies itemized in
    `results/platform-evidence` are part of that figure. After the December 10 ET cutoff, the
    December 12 app export shows another $15.88, including the query-switch test ($13.89), the XRD
    follow-up ($1.44) and $0.55 from the end of an earlier job. The unrounded amounts total
    $198.13 to the nearest cent, with $0 billed.
  - OpenRouter, Eric's account: $2.89 of the $15 credit, read on December 9.
  - White Circle on Rex's account, as the second agent read it: $0.56 and an estimated $9.76 of grants over
    4,128 judgments of synthetic notes, nothing paid. Nebius: under one cent for 56 synthetic notes, an
    estimate by rate. Neither service graded the model.
  - White Circle on Eric's workspace: 289 checked messages on December 8 for two panels of synthetic replies
    (`results/wc-omit-2`, `results/wc-veto-1`). The usage API reported a cost of zero. At the rate of the
    earlier trials that is about $0.72 of promotional credit, and the balance was not read.

Team lead: @ericzhou12
