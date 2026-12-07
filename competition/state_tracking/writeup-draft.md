# Inkling 2 Mini tracks state in fewer tokens after one offline RL run

Draft of December 7 for Eric and Rex to rewrite in their own words. The rules make the writeup the
participants' text. Every number below comes from a readout under `results/`, named beside it.

Team lead: @ericzhou12. Team: @ericzhou12 and @rexziywbang. Track: `ft-inkling`. Model:
`thinkingmachines/Inkling-2-Mini` at revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`.

## What we did

We post-trained Inkling 2 Mini with Halo's offline GRPO so that it follows a list of updates to a few
quantities in fewer generated tokens and stays right. The reward is a published efficiency score, and the
training data is 2,256 replies the release sampled itself.

| | Release | Our adapter |
|---|---|---|
| Held-out questions, unseen wording, one seed, 54 answered by both (`heldout-1`) | 49 right, 453 generated tokens | 54 right, 250 tokens |
| Development questions, three sampling seeds, 180 replies each (`dev-eval-1`) | 177 right, 387 tokens, 70.6 s a reply | 179 right, 227 tokens, 46.7 s a reply |
| Efficiency score on those 180, the eval command's number | 0.496 | 0.701 |

The adapter writes 45% fewer generated tokens on the held-out questions and 41% fewer on the development
ones. Every miss by the release was a reply cut off at the 768-token limit, so the claim is fewer tokens with
no answer lost, and not that the adapter is more accurate. Two held-out jobs hit their time limits: 6 release
replies and 4 adapter replies of 60 are missing, and they were not rerun.

## Why this task

- The release needs its reasoning here. On 300 questions it answers 5.1% right when it must answer at once
  and 99.7% with minimal reasoning, at 372 tokens a reply (`probe-st-1`).
- It tracks about two steps without writing: direct answers to chains of 1, 2, 4 and 6 steps are right 99%,
  62%, 12% and 5% of the time (`probe-st-2`).
- Right replies to one prompt differ in length. The shortest of eight averages 305 tokens against a median
  of 364 (`probe-st-2`). A reward can choose between them.

## The task and the score

A question gives four bins with counts, twelve updates (add, remove, double, move, copy, swap) and asks what
one bin holds. `generator.py` draws it by split and seed. The train, development and held-out splits share no
bin name and no sentence. No held-out prompt shares more than 0.8% of its word 5-grams with a training prompt,
and no development prompt more than 3%.

The score is the overthinking-adjusted accuracy of OptimalThinkingBench (arXiv 2508.13141). A right reply
earns 1 less its generated tokens over 768, and a wrong or cut-off reply earns 0. The 768 is 64 tokens a
step, fixed before any training.

## Method

1. Sample. The hosted release answered 300 training questions eight times each at minimal reasoning effort
   and temperature 0.7: 2,400 replies, 2,397 right, 331 tokens on average (`pool-st-1`).
2. Reward. Each reply gets its score above. A prompt's eight replies are one group.
3. Train. Halo's `scripts/training/grpo/offline.py` with its DAPO loss on 282 groups, 18 more held out for
   validation: LoRA of rank 16 on the text tower's attention, learning rate 2e-5, one epoch, 71 optimizer
   steps, seed 0, 33 minutes on one H200 (`e-grpo-1`).
4. Compare. Supervised training on the highest-scoring right reply to each of the same prompts, 72 steps at
   1e-4. This comparison was registered before either adapter was scored.

## Results

RL against supervised training on the same prompts:

| | Right | Generated tokens | Difference in score, RL less supervised |
|---|---|---|---|
| Development, seed 0, 60 questions | 59 against 60 | 226 against 335 | 0.129, interval 0.095 to 0.167 |
| Held-out, 56 questions both answered | 56 of 56 against 57 of 60 | 250 against 398 on the 54 shared | 0.189, interval 0.140 to 0.247 |

The two recipes differ in learning rate, so this compares recipes as well as methods.

No setting does the same. The release at reasoning effort 0.1, 0.05 and 0.02 writes 384, 375 and 368 tokens
on the development questions, and the adapter is ahead of the lowest by 0.173 in score, interval 0.134 to
0.213 (`effort-screen-2`). One sentence asking for a minimal draft, tested on the hosted release, left it at
398 tokens against 383 (`probe-st-2`).

Outside the task it was trained on:

- 50 public math problems at default effort, 30 from MATH-500 and 20 from GSM8K, integer answers, one seed
  (`math-guard-1`): the adapter 46 right at 537 tokens, the release 45 at 665. No problem the release got
  right was lost. The 19% fewer tokens has an interval of 61 to 221 tokens a reply. Every miss in both models
  was a cut-off, so this set is near its ceiling and shows a sign of transfer, not equal accuracy.
- 100 general controls at default effort, 25 each of instruction following, knowledge, arithmetic and tool
  calls (`role_conflict/results/general-controls-1`): both 100 of 100, the adapter at 85 tokens against 104.
- Predicting what Python code prints, CRUXEval-O: one pilot was cancelled with 17 of 96 replies and supports
  no claim (`crux-o-1`). A second run of 64 questions is registered and not yet run (`crux-o-2`).

What the adapter changed is how it writes, and it still writes every step. A typical line is "1 shift 8
juniper->heron: j=19, h=31." On the held-out questions it writes the updated number at 98% of steps
(`written-updates`).

## What did not work

- Tracking without writing. A reward on the answer alone, trained on direct answers, left the share right at
  four and six steps where the release has it. Supervised training on the same prompts gained 14 points at
  two steps and nothing past them (`silent-rl-1`).
- Scratchpads written by a program. At every step they reach 128 tokens with 58 of 60 right, and at every
  second step they lose 23 answers of 60 (`dev-eval-1`). We dropped them because a program writes them for
  one task, and kept their numbers.

## How to reproduce

```bash
# score a model: the one eval command, 60 development questions at seeds 0, 1 and 2
python -m competition.state_tracking.evaluate --split dev --model SNAPSHOT --out OUT/release
python -m competition.state_tracking.evaluate --split dev --model SNAPSHOT --out OUT/adapter --adapter ADAPTER
python -m competition.state_tracking.compare --first OUT/release --second OUT/adapter
```

It runs in the public Halo image on one GPU, about 3.5 hours for the release and 2.3 for the adapter on an
H200. `--n-sets 1 --seeds 0` is six questions. Training from the saved pool is in
[README.md](README.md), with the recipe `inkling2-mini-offline-grpo-lora.yaml`.

## Third-party models and data

- `thinkingmachines/Inkling-2-Mini` at the revision above; hosted for sampling as
  `thinkingmachines/inkling-2-mini` on OpenRouter, provider `primeintellect/fp4`.
- Halo 1.3.0, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- MATH-500, `HuggingFaceH4/MATH-500` at `6e4ed1a2`; GSM8K, `openai/gsm8k` at `740312ad`.
- CRUXEval, `facebookresearch/cruxeval` at `190faf16`, MIT.
- Method sources: OptimalThinkingBench (arXiv 2508.13141) for the score, ThinkPrune (arXiv 2504.01296) and
  Arora and Zanette (arXiv 2502.04463) for rewarding short right answers, Chain of Draft (arXiv 2502.18600)
  for the prompt comparison.

## Platforms used

- Modal. All training and all scoring of local models, on H200 with the public Halo image. Eric's workspace:
  $130 metered through December 7 across this project and an earlier one of ours, about $96 of it here, all
  on competition credits. Rex's workspace: the held-out comparison and the interrupted runs; amount to add.
- OpenRouter. Sampling the hosted release for the probes and the training pools: $2.65 in all, of which the
  training pool was $0.20.
- Hugging Face. The model's weights, and the adapter, dataset and this page once published.

## Limits

- One training run at one seed. A retrain from the recipe has not been scored.
- The held-out comparison is one sampling seed with 10 of 180 replies missing.
- The saving is shorter writing of every step. The model does not skip steps and does not track silently.
- Transfer is shown on 50 integer-answer math problems at one seed and on easy controls. The code benchmark
  is not yet measured.
- Lists of 24 and 48 steps were measured for the release alone, not for the adapter.

## Open before publishing

CRUX-O-2; the supervised adapter on the math problems; the retrain and the shuffled-reward control on Rex's
side; Rex's Modal amount; the Hugging Face addresses of the adapter and the dataset.
