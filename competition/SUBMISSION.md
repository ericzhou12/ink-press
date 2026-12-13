# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: modal, openrouter, white-circle, nebius
- Team lead: @ericzhou12
- Branch of the public fork that holds the final code: work

## What changed and why

We post-trained Inkling 2 Mini with Halo's offline GRPO to follow a list of updates to a few quantities in
fewer generated tokens and stay right. It trained on 2,256 replies the release sampled itself to 282 questions,
with a reward that pays a right answer more the fewer tokens it took. The study is under
`competition/state_tracking` and uses the loader and collector of `competition/role_conflict`. Nothing in
`halo/` is changed.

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

The adapter lost one answer the release had and gained three where the release was cut off.

## How to reproduce

```bash
python -m competition.state_tracking.reproduce erichyzhou/inkling-2-mini-state-tracking-lora \
    e7d89a9e12010ef07a568a5c73725371b2e62624 --smoke
```

One H200, 16 minutes. The command downloads the base model and the public adapter with no token and scores
six known questions at seed 0 for both models, with the adapter unmerged. From a fresh clone it took 937
seconds and gave the same twelve replies as the archived seed-0 replies of `results/dev-eval-1`
(`results/cold-run/cold-smoke-1`). Without
`--smoke` it runs the whole headline job: run once on December 10 from a fresh clone with an empty model
cache, it took 361 minutes and gave all 360 replies again, the same in text, finish reason and token counts
(`results/cold-run`). The manifest holds the command that scores one model and the training command.

## What it builds on

The efficiency credit is adapted from [OptimalThinkingBench](https://arxiv.org/abs/2508.13141). Rewarding brevity follows
[ThinkPrune](https://arxiv.org/abs/2504.01296) and
[Training Language Models to Reason Efficiently](https://arxiv.org/abs/2502.04463). The task design follows
[Entity Tracking in Language Models](https://arxiv.org/abs/2305.02363) and
[LEGO](https://arxiv.org/abs/2206.04301), and the prompt-only comparison
[Chain of Draft](https://arxiv.org/abs/2502.18600). Test sets:
[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500),
[GSM8K](https://huggingface.co/datasets/openai/gsm8k), [CRUXEval](https://github.com/facebookresearch/cruxeval),
[Reasoning Gym 0.1.25](https://arxiv.org/abs/2505.24760) and
[IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval), whose
prompts two panels use, the first preempted before any reply was graded.

## Limits

- The task asks about the first bin. Each two-digit answer uses one starting count. Both models scored
  36/36 on later bins in a separate test. One first-bin miss left the adapter at 35/36 pairs against 36/36.
- The XRD pilot used synthetic logs and different inference stacks, so it cannot isolate an RL effect.
- One training seed is submitted, and the held-out comparison is one sampling seed with 10 replies missing, 6
  of the release's 60 and 4 of the adapter's 60.
- Off the task no advantage over supervised training is shown: on 100 Reasoning Gym questions a supervised
  adapter is right on 98 at 419 generated tokens and this adapter on 95 at 354.
- On 18 lists of 24 steps the adapter was right on 17 where the release was right on 18.
- On 80 IFEval prompts at minimal effort the release meets every instruction on 68 and the adapter on 69, which
  is one sample and not evidence of no harm.

## Agent sessions

The manifest links the Claude sessions and a [partial, sanitized Codex export](codex-trajectories.tar.gz).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ericzhou12, 2026-12-01
- Rules read and accepted by: @rexziywbang, 2026-12-03
