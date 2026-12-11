---
license: apache-2.0
task_categories:
- text-generation
language:
- en
tags:
- halo
- offline-grpo
- state-tracking
---

# State-tracking replies with efficiency rewards

The training data of a LoRA adapter for `thinkingmachines/Inkling-2-Mini`, made for the White Circle Halo
Competition, track `ft-inkling`. Team lead: @ericzhou12, with @rexziywbang.

Writeup: WRITEUP_ADDRESS

Code: [ericzhou12/halo, branch `work`](https://github.com/ericzhou12/halo/tree/work/competition/state_tracking)

## What a row is

A row is one question with eight replies the release gave to it and a reward for each: the shape Halo's
offline GRPO trains on.

| Field | What it holds |
|---|---|
| `prompt` | the system message and the question |
| `completions` | eight replies, each with its reasoning and its answer |
| `rewards` | one number a reply: max(0, 1 − generated tokens / 768) if its answer is right, else 0. Replies were sampled with up to 1,536 tokens, so a right reply over 768 earns 0 |
| `reasoning_effort` | `minimal`, the effort the replies were sampled at |
| `item_id` | the question's id in the generator |

There are 282 training rows with 2,256 replies and 18 validation rows with 144. The repository holds them as
`train.jsonl` and `validation.jsonl`. Halo's training script reads the validation rows as its local `test` split.
Neither file is a split the adapter is evaluated on.

## How it was made

1. Questions. `competition/state_tracking/generator.py` draws them: four bins with counts, twelve updates
   (add, remove, double, move, copy, swap) and a question about one bin, which is always the first of the
   four in the starting line. Every answer has two digits. These are 300 questions of the train
   split at seed 0.
2. Replies. The hosted release, `thinkingmachines/inkling-2-mini` on OpenRouter with the provider pinned to
   `primeintellect/fp4`, answered each question at sampling seeds 0 to 7: minimal reasoning effort, temperature
   0.7, a limit of 1,536 generated tokens. Of the 2,400 replies 2,397 are right, at 331 generated tokens on
   average.
3. Rewards and rows. `competition/state_tracking/pool.py` scores each reply and keeps the questions whose
   eight replies earn at least two different rewards. The last three sets of questions are the validation rows.

## What it is kept apart from

The generator's train, development and held-out splits share no bin name and no wording of a step or a
question. The system message is the same in all three. No development question shares more than 3% of its word
5-grams with a training question, and no held-out question more than 0.8%, which is that system message.
Neither set repeats a training question, and none of their questions repeats the full pattern of a training
question's 12 steps, whatever the bins are called and with the amounts left out.

The pattern of the steps an answer depends on does recur from training: for 19 of the 60 development questions
and 20 of the 60 held-out ones, all but one of them questions whose answer depends on one or two steps. So the
two splits test new wording and new full lists of the same task. They do not test operations the model never
saw (`competition/state_tracking/results/prompt-overlap`).

## Limits

One task and one model's replies to it. The reward measures length among right answers and nothing else, so
it can teach a model to write less, and it cannot teach it an answer the release did not already find.
