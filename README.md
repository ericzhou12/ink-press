# The Ink Press

A LoRA adapter for Inkling 2 Mini, trained only on small bin-counting puzzles, that gets 179 of 180 answers right in 41% fewer generated tokens than the original model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/replies-dark.png">
  <img src="docs/assets/replies-light.png" alt="180 paired replies sorted by the release's length. The adapter is shorter on every one: 387 to 227 mean generated tokens, 177 to 179 right answers of 180, 0.50 to 0.70 mean credit. Three release replies are cut off at 768 tokens; the adapter has one wrong answer.">
</picture>

**[Write-up](https://ericzhou12.github.io/writing/the-ink-press/)** · **[Replay all 360 replies](https://huggingface.co/spaces/erichyzhou/ink-press)** · **[Adapter weights](https://huggingface.co/erichyzhou/inkling-2-mini-state-tracking-lora)**

Long reasoning traces spend many of their tokens restating intermediate state. We asked whether a model can be trained to write that state down more briefly without losing it, and whether the habit carries over to tasks it was never trained on. The training was one epoch of offline GRPO, about half an hour on one H200. Below, *release* means the published Inkling 2 Mini and *adapter* means the same model with our LoRA.

This is a post-training competition entry (track `ft-inkling`) by [Eric Zhou](https://github.com/ericzhou12) and [@rexziywbang](https://github.com/rexziywbang). The recorded replies are in the repository, so the main results can be [rechecked on a CPU](#check-it-yourself-on-a-cpu).

Contents: [Task](#the-task) · [Method](#method) · [Results](#results) · [Does the reward do it?](#does-the-reward-do-it) · [Rigor](#how-the-results-were-kept-honest) · [Check it](#check-it-yourself-on-a-cpu) · [Repository map](#repository-map) · [Limits](#limits)

## The task

Four named bins hold some units. Twelve updates change them, and the question asks what one bin holds at the end. A program can check every answer, and nothing is needed to solve it except keeping track. Here is one development question:

> To begin with, 27 units are in the juniper bin, 26 units are in the ember bin, 29 units are in the amber bin, 23 units are in the heron bin.
>
> 1. Shift 8 units out of the amber bin and into the heron bin.
>
> *(six more updates)*
>
> 8. Change the heron bin so that its count equals that of the ember bin.
> 9. Make the heron bin hold twice what it holds now.
> 10. Make the amber bin hold twice what it holds now.
> 11. Change the juniper bin so that its count equals that of the heron bin.
> 12. Shift 5 units out of the ember bin and into the heron bin.
>
> When every step is done, how many units does the juniper bin hold? Reply with only the number.

Both models answer 64, which is right. The release takes 389 tokens and the adapter 227, close to each model's average. This is what each wrote from step 8 on:

| | Release, 389 tokens | Adapter, 227 tokens |
|---|---|---|
| 8 | Change heron bin so count equals ember bin: heron := 32 (ember 32). Note operation likely set heron count to equal ember, not shift; no units transferred? Wording "Change the heron bin so that its count equals that of the ember bin" implies adjust heron to 32. Could imply add/remove units? We only need juniper, but later steps depend. | heron = ember: heron 32. |
| 9 | Make heron bin hold twice what it holds now: heron 64. | heron = twice now: 64. |
| 10 | Make amber bin hold twice what it holds now: amber 66. | amber = twice now: 66. |
| 11 | Make juniper bin equal heron: juniper 64. | juniper = heron: 64. |
| 12 | Shift 5 out of ember into heron: ember 27, heron 69. Juniper unchanged 64. Answer 64. | shift 5 ember->heron: ember 27, heron 69. Juniper remains 64. |
| after | Check step 8 maybe if heron equals ember by adding units from somewhere? Doesn't affect juniper until step 11, but heron after step 8 = ember 32, then doubled 64, juniper set 64. yes. Final only number. | Final 64. |

The adapter still writes the updated count at nearly every step. What goes is the restated instruction and the second-guessing. (Question `dev-bins-0000::depth-6`, sampling seed 1, in [`paired-dev-1`](competition/state_tracking/results/paired-dev-1).)

Writing something down is necessary. Asked to answer directly, the release is right on 99% of one-step chains, 12% of four-step chains and 5% of six-step chains ([figure](competition/state_tracking/figures/32-direct-answers.png)). Asking for shorter drafts did not help either: on 60 questions the replies grew from 383 to 398 tokens ([figure](competition/state_tracking/figures/28-draft-instruction.png)).

## Method

```mermaid
flowchart LR
    G["Generator<br/>300 questions"] --> S["Release answers each<br/>8 times: 2,400 replies"]
    S --> R["Reward each reply<br/>right: 1 − tokens / 768<br/>wrong or over 768: 0"]
    R --> T["Offline GRPO, LoRA r = 16<br/>282 groups, 1 epoch, 71 steps"]
    T --> E["Score both models on<br/>new names and new wording"]
```

**Data.** The model's own replies are the training set: 2,256 replies to 282 questions, with 18 further questions held for validation. Training, development and held-out questions share no bin name and no wording of a step or a question. None repeats a full list of steps from training, though the shorter pattern of steps an answer depends on does recur for 19 of the 60 development and 20 of the 60 held-out questions.

**Reward.** A right reply earns `1 - tokens / 768`, floored at zero. A wrong reply earns nothing, so being brief pays only when the answer is right. The same formula is the evaluation score, called *credit* below.

**Training.** Offline GRPO with the DAPO loss compares the eight replies to a question with each other, so it needs no live sampling. The LoRA has rank 16 and sits on the text tower's attention, 7.7 million parameters in all. The full recipe is [one YAML file](competition/state_tracking/inkling2-mini-offline-grpo-lora.yaml), and the reward is in [`budgets.py`](competition/state_tracking/budgets.py).

## Results

The headline run scores both models in one job on one H200: 60 development questions at three sampling seeds, 180 replies each ([record](competition/state_tracking/results/paired-dev-1/README.md)).

| | Release | Adapter |
|---|---:|---:|
| Mean credit | 0.496 | **0.701** |
| Right answers of 180 | 177 | **179** |
| Mean generated tokens | 387.1 | **226.6** |
| Replies cut off at 768 tokens | 3 | **0** |
| Mean seconds a reply | 69.7 | **47.7** |

The paired gain in credit is +0.205, with a 95% interval of +0.170 to +0.236 over the ten question sets. The adapter gained three answers where the release was cut off and lost one that the release had right.

The saving also shows up on harder versions of the task and, at a smaller size, on tasks unlike it. Every row below except the first is one sampling seed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/every-test-dark.png">
  <img src="docs/assets/every-test-light.png" alt="Mean generated tokens and right answers of the release and the adapter on ten tests. Savings run from 38 to 47 percent on the trained task and its variants, and from 19 to 26 percent on Reasoning Gym, CRUXEval-O, math problems and IFEval.">
</picture>

Right answers barely move in either direction, and these samples are too small to show that accuracy is equal.

**Against supervised training.** We also fine-tuned on the shortest right reply to each of the same questions. On the 54 held-out questions all three models answered, the release is right on 49 at 453 tokens, the supervised adapter on 51 at 398 and the RL adapter on 54 at 250. Off the task that order does not hold: on 100 Reasoning Gym questions the supervised adapter is right on 98 at 419 tokens and the RL adapter on 95 at 354.

## Does the reward do it?

Fine-tuning on short puzzles might shorten replies whatever the reward says. To check, we trained three adapters on the same replies with the same reward values in each group, and changed only which right replies got the high ones.

<p>
  <img src="competition/state_tracking/figures/09-reward-assignment.png" width="49%" alt="Shortest first, permuted and reversed rewards give 222, 393 and 594 tokens a reply and 59, 59 and 46 right of 60.">
  <img src="competition/state_tracking/figures/10-reward-assignment-off-task.png" width="49%" alt="On Reasoning Gym, shortest-first rewards give 323 tokens and 99 right of 100; permuted rewards give 470 tokens and 97 right.">
</p>

Shuffling the rewards removes the saving, and reversing them makes replies longer than the release's. The gap between shortest-first and shuffled remains on Reasoning Gym, which none of them trained on. These are separate adapters at training seed 2 ([on the task](competition/state_tracking/results/rank-direction-1/README.md), [off the task](competition/state_tracking/results/reward-transfer-1/design.md)).

We had also hoped the model might learn to hold state without writing it. It did not: a separate adapter rewarded only for direct answers [missed the bar we set in advance](competition/state_tracking/results/silent-rl-1/readout.json).

## How the results were kept honest

**Rules first, then replies, then grades.** For each main test, the design with its questions, settings and pass condition was committed before any reply existed, and the raw replies or their checksums were committed before grading. The commit history holds that order, and a design that was amended before its replies were read says so:

| Test | Design frozen | Replies archived | Graded |
|---|---|---|---|
| Held-out questions | [`f0887fc`](https://github.com/ericzhou12/ink-press/commit/f0887fc) | [`2c3b835`](https://github.com/ericzhou12/ink-press/commit/2c3b835) | [`da23d10`](https://github.com/ericzhou12/ink-press/commit/da23d10) |
| Three reward assignments | [`8b392a2`](https://github.com/ericzhou12/ink-press/commit/8b392a2) | [`1af01ed`](https://github.com/ericzhou12/ink-press/commit/1af01ed) | [`99f6328`](https://github.com/ericzhou12/ink-press/commit/99f6328) |
| Lists of 24 steps | [`b47f840`](https://github.com/ericzhou12/ink-press/commit/b47f840) | [`9ee6899`](https://github.com/ericzhou12/ink-press/commit/9ee6899) | [`d3386fe`](https://github.com/ericzhou12/ink-press/commit/d3386fe) |
| Reasoning Gym | [`9616886`](https://github.com/ericzhou12/ink-press/commit/9616886) | [`ae01b05`](https://github.com/ericzhou12/ink-press/commit/ae01b05) | [`509916b`](https://github.com/ericzhou12/ink-press/commit/509916b) |
| IFEval | [`6cf40fe`](https://github.com/ericzhou12/ink-press/commit/6cf40fe) | [`8847d72`](https://github.com/ericzhou12/ink-press/commit/8847d72) | [`503dd44`](https://github.com/ericzhou12/ink-press/commit/503dd44) |

**Misses are reported as misses.** Besides the direct-answer test above, these comparisons failed a condition set for them in advance:

- [Lists of 24 steps](competition/state_tracking/results/mit-length-1/README.md) allowed no lost answer, and the adapter lost one.
- [Questions about any bin](competition/state_tracking/results/query-switch-1/README.md) required as many fully solved pairs as the release. The adapter solved 35 of 36 against 36.
- [RL against supervised training on Reasoning Gym](competition/state_tracking/results/gym-sft-1/paired-audit.md) allowed two fewer right answers. The adapter had three fewer.

**The training reproduces.** Retraining from a clean checkout on another H200 cluster took 27 minutes and [gave the submitted weights byte for byte](competition/state_tracking/results/mit-rehearse-1/README.md). Two more training seeds save 39% and 40% on 36 new questions, against 38% for the submitted one ([record](competition/state_tracking/results/seed-stability-1/README.md)).

**So does the evaluation.** The full comparison was run once from a fresh clone with an empty model cache and the public weights. All 360 replies came back with [the same text, finish reason and token counts](competition/state_tracking/results/cold-run/README.md).

## Check it yourself on a CPU

This needs Python 3.12 or 3.13 and nothing else: no packages, downloads or GPU. It takes about 30 seconds.

```bash
git clone https://github.com/ericzhou12/ink-press.git
cd ink-press
python3 -BS -m competition.state_tracking.verify_results
```

```text
Matched three rosters, the GRPO rows, reward assignments and training recipe.
Matched the hosted prompt control and the separate local effort comparisons.
Matched paired-dev-1/audit.json
Matched heldout-1/readout.json
Matched rank-direction-1/readout.json
Matched dev-budget-frontier/summary.json
Matched written-updates/readout.json
Matched mit-length-1/readout.json
Matched mit-rehearse-1/readout.json
```

The [verifier](competition/state_tracking/verify_results.py) regenerates the training, development and held-out questions from their seeds, rebuilds the training rows, and regrades the saved replies. Each `Matched` report is byte-identical to the archived file. It works from saved replies and does not run the model.

To run the tests, or redraw the two figures made for this page:

```bash
pip install pytest matplotlib
python3 -B -m pytest competition/state_tracking competition/role_conflict -q
python3 -B docs/figures.py
```

Expect 16 failures, all in `test_reproduce.py`, `test_stage_adapter.py` and `test_stage_release.py`. They cover packaging the weights for upload and read a copy of the Apache 2.0 text, `APACHE-2.0.txt`, that is not at this repository's root. The other 1,070 tests pass, and 19 skip because they need optional packages.

Training and generation need one H200 and the GPU training image named in the [study README](competition/state_tracking/README.md), which has the commands for both.

## Repository map

```text
competition/
  SUBMISSION.md            the entry on one page
  submission.yaml          the full manifest: every headline figure, setting and limitation
  state_tracking/          the study
    README.md              commands for verifying, training and scoring
    design.md              the task and why it is built this way
    experiments.md         every test, with its record
    machine.py             the six operations and what an answer depends on
    generator.py           questions by split, seed and size
    budgets.py             the reward and the evaluation score
    pool.py                sampled replies into training rows
    evaluate.py            generate, answer and grade, in one command
    verify_results.py      the CPU check above
    results/               one folder a test: design, replies or graded fields, readout
    figures/               32 figures, each listed with the file it is drawn from
    cards/                 the model and dataset cards
    space/                 the interactive article
  role_conflict/           an earlier project; the study reuses its model loader and reply collector
docs/                      the figures on this page and the script that draws them
```

Good places to start are [`design.md`](competition/state_tracking/design.md) for the task, [`experiments.md`](competition/state_tracking/experiments.md) for the evidence, and [`writeup-numbers.md`](competition/state_tracking/writeup-numbers.md), which traces the study's numbers to fields in the result files.

## Limits

- **The task is narrow.** Its questions ask about the first bin, and each two-digit answer follows from one starting count. In a separate test both models scored 36/36 on later bins, and the adapter solved 35/36 pairs against 36/36 after one first-bin miss.
- **One training seed is submitted.** The held-out comparison is one sampling seed with 10 replies missing after two jobs hit their time limits: 6 of the release's 60 and 4 of the adapter's 60.
- **No advantage over supervised training is shown off the task.** On Reasoning Gym the RL adapter is shorter and less accurate than the supervised one (95 right at 354 tokens against 98 at 419).
- **Its errors can be harder to spot.** The release and the adapter are each wrong on 5 of those 100 questions. Four of the release's five are cutoffs a caller can detect; four of the adapter's five ended normally with a wrong answer.
- **Longer lists cost an answer.** On 18 lists of 24 steps the adapter was right on 17 and the release on 18.
- **IFEval is one sample at minimal effort.** The release meets every instruction on 68 of 80 prompts and the adapter on 69, which is not evidence of no harm.
- **The X-ray diffraction (XRD) pilot isolates nothing.** It used synthetic logs and ran the two models on different inference stacks, so it cannot show an effect of the training.
- **Keep the adapter unmerged.** In a simulation on samples of the base weights, storing a merge in BF16 rounded 76% to 77% of the changed entries back to the base value. No merged model was scored.

The [manifest](competition/submission.yaml) has the longer list under `limitations`.

## Credits

Built by [Eric Zhou](https://github.com/ericzhou12) (team lead) and [@rexziywbang](https://github.com/rexziywbang) in December 2026. The commit history keeps the work of both.

The [training](https://huggingface.co/datasets/erichyzhou/inkling-2-mini-state-tracking-train) and [evaluation](https://huggingface.co/datasets/erichyzhou/inkling-2-mini-state-tracking-eval) data are on Hugging Face.

## References

- **Base model:** [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Thinking Machines
- **Method:** GRPO, from [DeepSeekMath](https://arxiv.org/abs/2402.03300); [LoRA](https://arxiv.org/abs/2106.09685)
- **Score:** adapted from [OptimalThinkingBench](https://arxiv.org/abs/2508.13141)
- **Rewarding brevity:** [ThinkPrune](https://arxiv.org/abs/2504.01296); [Training Language Models to Reason Efficiently](https://arxiv.org/abs/2502.04463)
- **Task design:** [Entity Tracking in Language Models](https://arxiv.org/abs/2305.02363); [LEGO](https://arxiv.org/abs/2206.04301)
- **Prompt-only comparison:** [Chain of Draft](https://arxiv.org/abs/2502.18600)
- **Test sets:** [Reasoning Gym](https://arxiv.org/abs/2505.24760), [CRUXEval](https://github.com/facebookresearch/cruxeval), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval)
