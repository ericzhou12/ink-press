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
itself to 282 questions, and the reward is a published efficiency score: a right answer earns more the fewer
tokens it took. The study is under `competition/state_tracking`, with the task generator, the reward and
scorers, the recipe, the eval command and every raw result. It uses the model loader and reply collector of
`competition/role_conflict`, an earlier project of ours in the same repository. Nothing in `halo/` is changed.
On the 54 held-out questions that the release, the adapter and a supervised adapter all answered, the adapter is
right on 54 at 250 generated tokens, the release on 49 at 453 and the supervised adapter on 51 at 398.

## Result

The headline number is the mean efficiency credit on the eval command's 60 development questions at sampling
seeds 0, 1 and 2: a right reply earns 1 minus its generated tokens over 768, and a wrong or cut-off reply earns
0. The release scores 0.4959 and the adapter 0.7009. Both were measured in one job on one H200, in the public
Halo image, at temperature 0.7 and minimal reasoning effort, three sampling seeds each, training seed 0
(`results/paired-dev-1`).

- Credit at sampling seeds 0, 1 and 2: 0.5004, 0.4955 and 0.4919 for the release; 0.6938, 0.7029 and 0.7061
  for the adapter.
- Mean generated tokens over 180 replies: 387.1 for the release, 226.6 for the adapter.
- Right answers of 180: 177 and 179. Replies cut off at 768 tokens: 3 and 0.
- Mean seconds a reply in the same job: 69.7 and 47.7.

The adapter was wrong on one question the release had right, and right on three where the release was cut off.

## How to reproduce

```bash
python -m competition.state_tracking.evaluate --split dev --model thinkingmachines/Inkling-2-Mini --out OUT \
    --adapter ADAPTER_DIR
```

`ADAPTER_DIR` holds the adapter's files, and leaving out `--adapter ADAPTER_DIR` scores the base model. Each
call needs a fresh `OUT` directory. One GPU. In the headline job the three seeds took 3.5 hours of requests for
the release and 2.4 for the adapter on an H200, and `--n-sets 1 --seeds 0` scores six questions.

```bash
bash competition/state_tracking/train.sh OUT
```

This retrains the adapter from the pool saved in the repository: 27 minutes on one H200 from a clean checkout,
and the weights it gave match the submitted adapter's byte for byte (`results/mit-rehearse-1`). `run.command`
in the manifest is not set yet.

## What it builds on

- OptimalThinkingBench, [arXiv 2508.13141](https://arxiv.org/abs/2508.13141): the efficiency score.
- ThinkPrune, [arXiv 2504.01296](https://arxiv.org/abs/2504.01296), and Training Language Models to Reason
  Efficiently, [arXiv 2502.04463](https://arxiv.org/abs/2502.04463): rewarding a right answer for its brevity.
- Entity Tracking in Language Models, [arXiv 2305.02363](https://arxiv.org/abs/2305.02363), and LEGO,
  [arXiv 2206.04301](https://arxiv.org/abs/2206.04301): the task design.
- Chain of Draft, [arXiv 2502.18600](https://arxiv.org/abs/2502.18600): the prompt-only comparison.
- Test sets: [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
  [GSM8K](https://huggingface.co/datasets/openai/gsm8k),
  [CRUXEval](https://github.com/facebookresearch/cruxeval) and Reasoning Gym 0.1.25,
  [arXiv 2505.24760](https://arxiv.org/abs/2505.24760).
- [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval): prompts
  of a panel that was prepared and not run.

## Limits

The adapter submitted is training seed 0. A second run, at seed 2, gives 222 generated tokens against 226 at
sampling seed 0, with 59 of 60 right each. The held-out comparison is one sampling seed with 10 of 180 replies
missing. The saving is shorter writing of each step, and a reward on the answer alone did not make the model
track more steps without writing. Outside the task the saving is measured against the release at one seed, on
math, code, Reasoning Gym and easy controls. On 100 Reasoning Gym questions a supervised adapter is right on 98
at 419 generated tokens and this adapter on 95 at 354, so no advantage of RL over supervised training is shown
off the trained task. On 18 lists of 24 steps the adapter was right on 17 where the release was right on 18. A
supervised adapter trained on scratchpads that a program wrote for this task is more efficient than this one on
it. The pattern of the steps an answer depends on recurs from training for 19 of 60 development and 20 of 60
held-out questions. No run asked either model for a longer or more detailed answer, so that is untested. The
manifest's `limitations` holds the full account.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ericzhou12, 2026-12-01
- Rules read and accepted by: @rexziywbang, 2026-12-03
