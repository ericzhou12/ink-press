# Every test we ran

One row for each test of the state-tracking study, in the order of the article's sections. A row says
when the test entered the repository, where it ran, what it asked, what came out and which figure draws it.
The link in the first column opens the test's own record, which holds its design and its numbers. Figure
numbers link to the images in [the figure folder](figures/README.md). Figures
[13](figures/13-tokens-saved-every-test.png) and [14](figures/14-right-answers-every-test.png) set all the
tests side by side. The release is Inkling 2 Mini as published and the adapter is the submitted LoRA. Where
two numbers stand side by side, the release comes first.

The earlier role-conflict project in the same repository is not listed here, apart from the easy controls
this study reuses.

## Probes, data and training

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`probe-st-1`](results/probe-st-1/manifest.json) | Dec 5 | hosted release, OpenRouter | Does the release need to write its steps on this task? Direct answers against reasoned ones. | A first look. The next probe has the fixed design and the numbers. | none |
| [`probe-st-2`](results/probe-st-2/design.md) | Dec 5 | hosted release, OpenRouter | The same with a fixed design: direct answers by number of updates, the spread of lengths, and one sentence asking for a short draft. | Direct answers right on 99%, 62%, 12% and 5% of chains of 1, 2, 4 and 6 updates. The sentence did not shorten replies: 383 to 398 tokens. | [28](figures/28-draft-instruction.png) |
| [`pool-st-1`](results/pool-st-1/design.md) | Dec 5 | hosted release, OpenRouter | Collect the training data: eight replies to each question. | 2,256 replies to 282 questions, 3 of them wrong. | none |
| [`e-grpo-1`](results/e-grpo-1/manifest.json) | Dec 6 | Eric's Modal, one H200 | Train the adapter: offline GRPO, LoRA rank 16, seed 0. | 71 steps in 1,965 seconds. This checkpoint is the entry. | none |
| [`mit-rehearse-1`](results/mit-rehearse-1/README.md) | Dec 7 | MIT cluster, one H200 | Does the training command give the same adapter from a clean checkout? | Yes, byte for byte, in 1,599 seconds. | none |

## 1. The result

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`dev-eval-1`](results/dev-eval-1/design.md) | Dec 6 | Eric's Modal | First scoring of the release and four adapters on the 60 development questions, sampling seed 0 and then seeds 1 and 2. | The adapter leads the release at each seed. Replaced as the headline by the same-job run below, which gave the same replies. | none |
| [`paired-dev-1`](results/paired-dev-1/README.md) | Dec 7 | Rex's Modal, one H200 | The headline: both models in one job, 60 questions at three sampling seeds. | Credit 0.496 to 0.701, tokens 387 to 227 (41% fewer), right 177 and 179 of 180, cut off 3 and 0, seconds 69.7 to 47.7. Every one of the 180 adapter replies is the shorter. | [01](figures/01-headline.png), [02](figures/02-tokens-by-question.png), [03](figures/03-right-within-tokens.png), [04](figures/04-right-within-seconds.png), [05](figures/05-tokens-by-depth.png), [06](figures/06-credit-by-sampling-seed.png) |
| [`heldout-1`](results/heldout-1/README.md) | Dec 6 | Rex's Modal | Held-out questions with other bin names and wording, for the release, a supervised adapter and the adapter. | On the 54 questions all three answered: right 49, 51 and 54, at 453, 398 and 250 tokens. 10 replies are missing after two timeouts. | [07](figures/07-held-out.png) |
| [`arithmetic-transfer`](results/arithmetic-transfer/README.md) | Dec 9 | no model run, an audit of prompts and replies | Do the held-out questions hold arithmetic the training never showed, and does the result hold there? | 23 such questions answered by both: right 22 and 23, at 409 and 236 tokens. | [25](figures/25-new-arithmetic.png) |
| [`effort-screen-2`](results/effort-screen-2/design.md) | Dec 6 | Eric's Modal | Would a lower reasoning effort give the saving without training? | No. The release writes 384, 375 and 368 tokens at minimal, 0.05 and 0.02 effort, the adapter 226. | [08](figures/08-without-training.png) |
| [`cold-run`](results/cold-run/README.md) | Dec 10 | Eric's Modal, one H200 | Does the manifest's command reproduce the headline from a fresh clone and an empty model cache? | Yes: all 360 replies the same in text, finish reason and token counts, in 361 minutes. A six-question rehearsal took 937 seconds. | [27](figures/27-reproduction-time.png) |

## 2. Why it is useful

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`dev-budget-frontier`](results/dev-budget-frontier/README.md) | Dec 7 | no model run, the development replies | How many answers are right within a token budget? | Within 256 tokens: 17 of 180 for the release and 145 for the adapter. | [03](figures/03-right-within-tokens.png), [24](figures/24-right-within-256-tokens.png) |
| [`transfer-economics`](results/transfer-economics/README.md) | Dec 7 | no model run, analyses of recorded replies | What do the savings and the errors cost a caller: thresholds, cutoffs a caller can detect, a bound on the missing held-out replies. | On Reasoning Gym each model is wrong on 5. Four of the release's are cutoffs, four of the adapter's ended normally. | [17](figures/17-errors-a-caller-can-see.png) |

## 3. What the reward changes

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`shuffle-1`](results/shuffle-1/README.md) | Dec 6 | Rex's Modal | Is it the order of the rewards that shortens replies? Train again with the same rewards shuffled among right replies. | Its adapters are read out in the next row. | none |
| [`rank-direction-1`](results/rank-direction-1/README.md) | Dec 7 | Rex's Modal | Three runs at training seed 2 on the same replies and reward values: shortest first, permuted, reversed. | 222, 393 and 594 tokens, with 59, 59 and 46 of 60 right. 77% of the saved tokens are in the text of the steps. | [09](figures/09-reward-assignment.png), [29](figures/29-where-the-saving-is.png) |
| [`reward-transfer-1`](results/reward-transfer-1/design.md) | Dec 7 | MIT cluster | Does the reward's assignment also set the length off the task? | On 100 Reasoning Gym questions: 323 tokens and 99 right for shortest first, 470 and 97 for permuted. The registered test passed. | [10](figures/10-reward-assignment-off-task.png) |
| [`weight-edit-1`](results/weight-edit-1/README.md) | Dec 7 | Rex's Modal | Can the adapter be improved by strengthening six late attention projections, and what does scaling the whole update do? | The edit failed its screen. Scaling the update by 0.5, 1, 1.09 and 1.5 gives 279, 228, 218 and 202 tokens, all 36 right. | [30](figures/30-scaling-the-update.png) |

## 4. Seeds

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`seed-stability-1`](results/seed-stability-1/README.md) | Dec 8 | MIT cluster | Does another training seed give the saving? Seeds 0, 2 and 3 against the release on 36 new questions. | All four right on all 36. Tokens 388 for the release and 239, 235 and 234: 38%, 39% and 40% fewer. | [11](figures/11-training-seeds.png), [12](figures/12-training-seeds-by-set.png) |
| [`gym-seed-3`](results/gym-seed-3/README.md) | Dec 9 | planned for the MIT cluster | The seed-3 adapter on Reasoning Gym. | Not run: the cluster could not be reached before its launch time. | none |

## 5. Limits and transfer

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`gym-probe-1`](results/gym-probe-1/design.md) | Dec 7 | hosted release, OpenRouter | A screen of the release on Reasoning Gym tasks, to choose tasks for a transfer test. | Used with the next two rows to fix the ten tasks. | none |
| [`gym-probe-2`](results/gym-probe-2/design.md) | Dec 7 | hosted release, OpenRouter | The same screen at easier settings. | See its record. | none |
| [`gym-audit`](results/gym-audit/README.md) | Dec 7 | no model run | An independent check of the two screens and their answer keys. | See its record. | none |
| [`gym-transfer-1`](results/gym-transfer-1/design.md) | Dec 7 | MIT cluster, both models in one job | Does the saving carry to ten Reasoning Gym tasks? | Right 95 and 95 of 100, tokens 471 to 354. Three answers changed in each direction. | [15](figures/15-off-task-tokens.png), [16](figures/16-reasoning-gym-by-task.png), [17](figures/17-errors-a-caller-can-see.png) |
| [`gym-sft-1`](results/gym-sft-1/design.md) | Dec 7 | Rex's Modal, a separate job | Is RL better than supervised training on the best sampled reply, off the task? | No advantage shown: the supervised adapter is right on 98 at 419 tokens, the adapter on 95 at 354. The registered test was missed. | [15](figures/15-off-task-tokens.png), [17](figures/17-errors-a-caller-can-see.png) |
| [`crux-o-1`](results/crux-o-1/README.md) | Dec 6 | see its record | A pilot on a fixed subset of CRUXEval-O code questions, with three models. | The row below is the comparison the article uses. | none |
| [`crux-o-2`](results/crux-o-2/design.md) | Dec 6 | Eric's Modal | Does the saving carry to predicting what Python code returns? | Right 59 and 60 of 64, tokens 389 to 288. | [15](figures/15-off-task-tokens.png) |
| [`math-guard-1`](results/math-guard-1/design.md) | Dec 6 | Eric's Modal | Does the adapter lose accuracy on public math problems at default effort? | Right 45 and 46 of 50, tokens 665 to 537. | [15](figures/15-off-task-tokens.png) |
| [`general-controls-1`](../role_conflict/results/general-controls-1/design.md) | Dec 3 | see its record | Easy controls: 25 each of instruction following, knowledge, arithmetic and tool calls. | 100 of 100 for both models. A ceiling. | [14](figures/14-right-answers-every-test.png) |
| [`detail-1`](results/detail-1/design.md) | Dec 7 | MIT cluster | Does the adapter still show its work and meet minimum lengths when asked? | Preempted after the release had answered 22 of 44. Nothing was graded. | none |
| [`ifeval-1`](results/ifeval-1/design.md) | Dec 9 | Rex's Modal | Does the adapter still follow written instructions? 80 IFEval prompts at minimal effort. | Every instruction met on 68 prompts for the release and 69 for the adapter. No loss seen on this sample. | [20](figures/20-ifeval-outcomes.png), [21](figures/21-ifeval-by-instruction.png) |
| [`mit-length-1`](results/mit-length-1/README.md) | Dec 7 | MIT cluster | Lists of 24 steps, twice the trained length. | Right 18 and 17 of 18, tokens 668 to 351. | [18](figures/18-lists-of-24-steps.png) |
| [`two-sources-1`](results/two-sources-1/design.md) | Dec 9 | Rex's Modal | Questions that ask for the sum of two bins, from one starting count or from two. | Right 77 and 80 of 80. On the two-count half, 39 and 40 of 40. | [19](figures/19-sum-of-two-bins.png) |
| [`query-switch-1`](results/query-switch-1/README.md) | Dec 11 | Rex's Modal | Every original question asks about the first-listed bin. What if it asks about another? | Bins listed later: 36 of 36 for both, with 40.7% fewer tokens. Listed first: 36 and 35. The combined rule failed by one pair. | [31](figures/31-asking-about-any-bin.png) |
| [`xrd-transfer-1`](results/xrd-transfer-1/design.md) | Dec 9 | hosted release, OpenRouter (pilot) | A panel on reading calibration logs. | The pilot failed its gate (559 tokens against 425 allowed), so the panel was closed. | none |
| [`e-sft-2`](results/e-sft-2/manifest.json) | Dec 6 | Modal | A supervised adapter trained on the best sampled reply to each question. | Behind the adapter on the task, by 0.189 in credit on 56 held-out pairs. On Reasoning Gym it is right more often and writes more. It is the supervised adapter of the rows above. | [07](figures/07-held-out.png), [24](figures/24-right-within-256-tokens.png) |
| [`compact-st-1`](results/compact-st-1/design.md) | Dec 6 | Modal | Supervised adapters trained on scratchpads a program wrote. | More efficient than the adapter on this task: 58 against 48 of 60 right within 256 tokens. Not the entry, since it needs a program for each task. | [24](figures/24-right-within-256-tokens.png) |
| [`silent-rl-1`](results/silent-rl-1/design.md) | Dec 6 | Modal, with a pool from OpenRouter | Can training on the answer alone make the model track more updates without writing? | No. Half right at 2.39 updates for the release, 2.46 after RL and 2.72 after supervised training. Neither met the registered bar. | [22](figures/22-answering-without-writing.png) |
| [`loop-rewrite-1`](results/loop-rewrite-1/design.md) | Dec 7 | MIT cluster | Does the number of loop passes (1, 3, 5) matter, on rewrite programs? | No reading: all 144 replies were cut off at 64 tokens. | none |
| [`loop-passes-1`](results/loop-passes-1/design.md) | Dec 7 | not run | The bin questions at 1, 3 and 5 loop passes. | Designed and deferred. | none |
| [`rewrite-depth-audit`](results/rewrite-depth-audit/README.md) | Dec 7 | no model run | Which rewrite programs can isolate the number of rounds, for the loop test. | See its record. | none |
| [`written-updates`](results/written-updates/README.md) | Dec 6 | no model run, the recorded replies | Does the adapter still write the updated number at each step? | Yes: on 635 of 648 held-out steps, against 554 for the release. | [23](figures/23-written-steps.png) |
| [`binding-probe-1`](results/binding-probe-1/README.md) | Dec 7 | see its record | Can a reader tell which written number belongs to which bin? | See its record. | none |
| [`adapter-geometry`](results/adapter-geometry/README.md) | Dec 7 | no model run, a calculation on weights | What happens to the update if the adapter is merged and stored in BF16? | 76% to 77% of changed entries round back to the base value. Keep the adapter unmerged. | [26](figures/26-merging-in-bf16.png) |

## 6. Data and evaluation

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`prompt-overlap`](results/prompt-overlap/README.md) | Dec 8 | no model run | Do development or held-out questions repeat training questions? | No full 12-step pattern repeats. Largest share of shared five-word sequences: 5 of 167 and 1 of 133. | none |
| [`modal-durability`](results/modal-durability/README.md) | Dec 7 | no model run | Why some detached jobs stopped, and how to launch so they do not. | An operating note. | none |

## Graders that were tried and not used

| Test | When | Where | What it asked | What came out | Figures |
|---|---|---|---|---|---|
| [`wc-binding-1`](results/wc-binding-1/README.md) | Dec 7 | White Circle, synthetic notes | Can an automatic judge tell which bin holds which number? | A calibration. No grade or reward of the study uses a judge. | none |
| [`wc-correction-1`](results/wc-correction-1/README.md) | Dec 7 | White Circle, synthetic notes | Does a judge treat short and long notes alike? | See its record. | none |
| [`wc-omit-1`](results/wc-omit-1/design.md) | Dec 7 | never run | A frozen design that was not run. | See its status. | none |
| [`wc-omit-2`](results/wc-omit-2/README.md) | Dec 7 | White Circle, synthetic notes | A second design on omitted steps. | See its record. | none |
| [`wc-veto-1`](results/wc-veto-1/README.md) | Dec 7 | White Circle, synthetic notes | A judge used as a veto. | See its record. | none |
| [`wc-reward-stress-1`](results/wc-reward-stress-1/design.md) | Dec 8 | offline | When would a brevity bonus favor a stale answer? | A design only. | none |
| [`wc-inventory-1`](results/wc-inventory-1/README.md) | Dec 9 | White Circle, synthetic notes | Can a process check catch a wrong note beside a right answer? | No: both policies missed 93 of 128 wrong short notes. | none |
| [`wc-state-evidence-1`](results/wc-state-evidence-1/README.md) | Dec 10 | White Circle, synthetic notes | Does giving the judge verified counts make it reliable? | No. Scale-up was closed. | none |
