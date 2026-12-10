---
base_model: thinkingmachines/Inkling-2-Mini
library_name: peft
license: apache-2.0
tags:
- lora
- halo
- offline-grpo
- reasoning-efficiency
---

# Inkling 2 Mini, state tracking in fewer tokens

A LoRA adapter for `thinkingmachines/Inkling-2-Mini`, made for the White Circle Halo Competition, track
`ft-inkling`. Team lead: @ericzhou12, with @rexziywbang.

Writeup: WRITEUP_ADDRESS

Code: [ericzhou12/halo, branch `work`](https://github.com/ericzhou12/halo/tree/work/competition/state_tracking)

The adapter was trained to shorten what the model writes while it follows a list of updates to a few
quantities, with reward only for right answers. It was trained with Halo's offline GRPO on replies the release
sampled itself, rewarded by how few tokens a right answer took. The table gives the counts right beside the
tokens for each test.

## Results

| Test | Release | With this adapter |
|---|---|---|
| Held-out questions, other bin names and other wording of steps and questions, one sampling seed, the 54 answered by all three models scored | 49 right, 453 generated tokens | 54 right, 250 tokens |
| Development questions, three sampling seeds, 180 replies each, both models in one job | 177 right, 387 tokens | 179 right, 227 tokens |
| 50 public math problems at default effort (MATH-500 and GSM8K, integer answers), one seed | 45 right, 665 tokens | 46 right, 537 tokens |
| 64 CRUXEval-O questions (what a Python function returns), one seed | 59 right, 389 tokens | 60 right, 288 tokens |
| 100 questions from ten Reasoning Gym tasks, one seed | 95 right, 471 tokens | 95 right, 354 tokens |

Token counts are all generated tokens, the final answer included. Every miss by the release on the held-out
questions was a reply cut off at the 768-token limit. Six more held-out questions are left out of that row
because two jobs hit their time limits and 10 replies are missing, 6 of the release's 60 and 4 of the
adapter's 60; those are absent replies, not wrong
ones. On the 180 development pairs the adapter was right on three questions where the release was cut off and
wrong on one the release had right. The held-out and math rows scored each model in its own job on one H200.

## How it was trained

- Base: `thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.
- Data: 2,256 replies of the release to 282 questions, eight a question, sampled at minimal reasoning effort
  and temperature 0.7. A right reply's reward is 1 minus its generated tokens over 768 and never below 0, and a wrong or cut-off
  reply's is 0.
- Method: Halo 1.3.0, `scripts/training/grpo/offline.py`, DAPO loss, LoRA of rank 16 and alpha 32 on the text
  tower's attention, learning rate 2e-5, one epoch, 71 optimizer steps, seed 0, 33 minutes on one H200.
- The adapter: 7,716,864 parameters in bf16, on five attention projections in each of the 24 layers. It holds
  no expert weights.
- Recipe: `competition/state_tracking/inkling2-mini-offline-grpo-lora.yaml` in the competition repository.
- To retrain: `bash competition/state_tracking/train.sh OUT`. From a clean checkout this took 27 minutes on one
  H200 and gave these weights byte for byte.

## How to use it

The adapter was trained and scored at minimal reasoning effort in the public Halo image
`public.ecr.aws/whitecircle/halo:hopper-1.3.0`. From the competition repository, with the adapter's files in
`ADAPTER_DIR`:

```bash
python -m competition.state_tracking.evaluate --split dev --model thinkingmachines/Inkling-2-Mini \
    --adapter ADAPTER_DIR --out OUT
```

The command loads the base model at the revision above, whatever the Hub repository holds later. Leave
`--adapter ADAPTER_DIR` out to score the base model the same way.

The command loads the adapter unmerged through Halo's loader, and that is the only way of running it we have
tested. We have tested no server. Halo's Inkling 2 page says that its adapter sync is refused for Inkling 2
Mini and that no engine run has served Mini's adapters. Halo's `scripts/after_training/merge_peft_adapters.py`
merges a LoRA adapter into its base model. We have not run it on this adapter.

Keep the adapter unmerged. Its updates are small beside the precision of BF16 weights. In a simulation on two
samples of the base weights, storing the merged weights in BF16 rounded 76% to 77% of the changed entries back
to the base value, and what was left had a cosine of 0.71 to 0.72 with the intended update. In FP32 all but 105
of 3.7 million sampled changes were kept. How a merged model behaves was not measured: no merged model was generated from or
scored.

## Limits

- The task is narrower than tracking several quantities. Every answer depends on one starting count, which a
  model follows through moves, copies and swaps. No question asks it to combine two tracked counts. On a
  separate panel of 80 questions that ask for the sum of two bins, the adapter is right on all 80 and the
  release on 77. In 40 of them the two bins trace back to two starting counts, and there it is 40 against 39.
- On 100 Reasoning Gym questions a caller sees fewer of its errors from the finish status. Each model is wrong
  on 5. Four of the release's five are replies cut off at the token limit, which a caller can detect. Four of
  the adapter's five ended normally with a wrong answer.
- This adapter is the run at training seed 0. A second run at seed 2 gives 222 generated tokens with 59 of 60
  right at sampling seed 0, where this one gives 226 with 59. On 36 new questions the runs at seeds 0, 2 and 3
  are right on all 36, as the release is, and write 38%, 39% and 40% fewer tokens than it. Only seed 3 was
  trained for that check, and with every answer right it says nothing about accuracy. On one of the 36 all
  three runs write 25 for a bin that holds 28. The answer does not depend on that bin, and all three answer
  right. The release writes 28.
- On 18 lists of 24 steps, twice the trained length, it wrote 47% fewer tokens and was right on 17 where the
  release was right on 18.
- The saving is shorter writing of each step. The adapter still writes the updated numbers at nearly every
  step. It was not tested without writing. A separate adapter, trained with a reward on the answer alone,
  did not track more steps without writing than the release.
- Outside the training task the saving is measured at one seed on 50 math problems, 64 code questions, 100
  questions of ten Reasoning Gym tasks and 100 easy controls, against the release. It is not a saving on
  every task: on one of the ten it wrote more, and on another about as much.
- On those 100 Reasoning Gym questions an adapter trained by supervised learning on the best sampled reply to
  each training question is right on 98 at 419 generated tokens, where this one is right on 95 at 354. On this
  sample this adapter is shorter and less accurate than that one, and no advantage of RL over supervised
  training is shown outside the training task.
- The held-out comparison is one sampling seed, with 10 replies missing, 6 of the release's 60 and 4 of the adapter's 60, after two jobs hit their
  time limits.
- IFEval was measured once, at minimal effort. On 80 of its prompts the release meets every
  instruction on 68 and the adapter on 69, which the rule fixed in advance reads as no loss seen on this
  sample and which is not evidence of no harm. The adapter was cut off on 2 replies and the release on 7, and
  the adapter's visible answers were shorter where both finished. Default reasoning effort was not tested.
