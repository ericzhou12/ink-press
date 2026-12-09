# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, openrouter
- Team lead: @ericzhou12
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Inkling 2 Mini with Halo's offline GRPO so that it follows a list of updates to a few
quantities in fewer generated tokens and stays right. The training data is 2,256 replies the release sampled
itself to 282 questions, and the reward adapts a published efficiency score: a right answer earns more the fewer
tokens it took. The study is under `competition/state_tracking` and uses the model loader and reply collector
of `competition/role_conflict`. Nothing in `halo/` is changed.

## Result

Mean efficiency credit on the eval command's 60 development questions: a right reply earns 1 minus its
generated tokens over 768, and a wrong or cut-off reply earns 0. One H200, public Halo image `hopper-1.3.0`,
both models in one job, three sampling seeds, temperature 0.7, minimal reasoning effort, training seed 0
(`results/paired-dev-1`). Figures are rounded against the adapter, and the manifest holds them in full.

| Point | Release | Adapter |
|---|---|---|
| Mean credit, the headline | 0.4960 | 0.7009 |
| Credit at sampling seeds 0, 1, 2 | 0.5005, 0.4955, 0.4919 | 0.6937, 0.7028, 0.7060 |
| Mean generated tokens, 180 replies | 387.1 | 226.7 |
| Right answers of 180 | 177 | 179 |
| Replies cut off at 768 tokens | 3 | 0 |
| Mean seconds a reply | 69.7 | 47.8 |

The adapter was wrong on one question the release had right, and right on three where the release was cut off.

## How to reproduce

```bash
python -m competition.state_tracking.evaluate --split dev --model thinkingmachines/Inkling-2-Mini --out OUT \
    --adapter ADAPTER_DIR
```

One H200. Leave out `--adapter ADAPTER_DIR` to score the base model, and keep the adapter unmerged. The three
seeds took 3.5 hours of requests for the release and 2.4 for the adapter. `run.command` in the manifest is not
set yet: it will run both models from the public adapter. `bash competition/state_tracking/train.sh OUT`
retrains the adapter in 27 minutes and gave the submitted weights byte for byte.

## What it builds on

- [OptimalThinkingBench](https://arxiv.org/abs/2508.13141): the efficiency score.
- [ThinkPrune](https://arxiv.org/abs/2504.01296) and
  [Training Language Models to Reason Efficiently](https://arxiv.org/abs/2502.04463): rewarding brevity.
- [Entity Tracking in Language Models](https://arxiv.org/abs/2305.02363) and
  [LEGO](https://arxiv.org/abs/2206.04301): the task design.
- [Chain of Draft](https://arxiv.org/abs/2502.18600): the prompt-only comparison.
- Test sets: [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
  [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [CRUXEval](https://github.com/facebookresearch/cruxeval)
  and [Reasoning Gym 0.1.25](https://arxiv.org/abs/2505.24760).
- [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval): prompts
  of two panels on instruction following, the first preempted before any reply was graded.

## Limits

- Every answer of the task depends on one starting count.
- One training seed is submitted, and the held-out comparison is one sampling seed with 10 replies missing, 6
  of the release's 60 and 4 of the adapter's 60.
- Off the task no advantage over supervised training is shown: on 100 Reasoning Gym questions a supervised
  adapter is right on 98 at 419 generated tokens and this adapter on 95 at 354.
- On 18 lists of 24 steps the adapter was right on 17 where the release was right on 18.
- On 80 IFEval prompts at minimal effort the release meets every instruction on 68 and the adapter on 69, which
  is one sample and not evidence of no harm.

The manifest's `limitations` holds the full account.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ericzhou12, 2026-12-01
- Rules read and accepted by: @rexziywbang, 2026-12-03
