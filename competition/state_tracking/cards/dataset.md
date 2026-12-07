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

There are 282 training rows with 2,256 replies and 18 validation rows with 144.

## How it was made

1. Questions. `competition/state_tracking/generator.py` draws them: four bins with counts, twelve updates
   (add, remove, double, move, copy, swap) and a question about one bin. These are 300 questions of the train
   split at seed 0.
2. Replies. The hosted release, `thinkingmachines/inkling-2-mini` on OpenRouter with the provider pinned to
   `primeintellect/fp4`, answered each question at sampling seeds 0 to 7: minimal reasoning effort, temperature
   0.7, a limit of 1,536 generated tokens. Of the 2,400 replies 2,397 are right, at 331 generated tokens on
   average.
3. Rewards and rows. `competition/state_tracking/pool.py` scores each reply and keeps the questions whose
   eight replies earn at least two different rewards. The last three sets of questions are the validation rows.

## What it is kept apart from

The generator's train, development and held-out splits share no bin name and no sentence. No development
question shares more than 3% of its word 5-grams with a training question, and no held-out question more than
0.8%. Neither set repeats a training question.

## Limits

One task and one model's replies to it. The reward measures length among right answers and nothing else, so
it can teach a model to write less, and it cannot teach it an answer the release did not already find.
