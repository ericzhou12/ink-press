# Every test we ran

Each of the 53 tests of the state-tracking study has an entry here, in the order of the article's
sections. An entry says what the test asked, what came out, where and when it ran, which figures draw it
and where its record is. The record is the test's own folder, with its design and its numbers. Dates are
the ones each record gives.

The release is Inkling 2 Mini as published and the adapter is the submitted LoRA. Where two numbers stand
side by side, the release comes first. Credit is 1 less the share of the token limit a right reply used,
and 0 for a reply that is wrong or cut off at the limit. An interval is a 95% interval from resampling
questions or sets of questions. A test with a rule had the rule written down before its replies were read.

Figures [13](figures/13-tokens-saved-every-test.png) and [14](figures/14-right-answers-every-test.png) set
the tests side by side, and [the figure folder](figures/README.md) lists every figure. The earlier
role-conflict project in the same repository is not listed here, apart from the easy controls this study
reuses.

## Contents

- Probes, data and training: [probe-st-1](#probe-st-1), [probe-st-2](#probe-st-2), [pool-st-1](#pool-st-1), [e-grpo-1](#e-grpo-1), [mit-rehearse-1](#mit-rehearse-1)
- 1. The result: [dev-eval-1](#dev-eval-1), [paired-dev-1](#paired-dev-1), [heldout-1](#heldout-1), [arithmetic-transfer](#arithmetic-transfer), [effort-screen-2](#effort-screen-2), [cold-run](#cold-run)
- 2. Why it is useful: [dev-budget-frontier](#dev-budget-frontier), [transfer-economics](#transfer-economics)
- 3. What the reward changes: [shuffle-1](#shuffle-1), [rank-direction-1](#rank-direction-1), [reward-transfer-1](#reward-transfer-1), [weight-edit-1](#weight-edit-1)
- 4. Seeds: [seed-stability-1](#seed-stability-1), [gym-seed-3](#gym-seed-3)
- 5. Limits and transfer: [gym-probe-1](#gym-probe-1), [gym-probe-2](#gym-probe-2), [gym-audit](#gym-audit), [gym-transfer-1](#gym-transfer-1), [gym-sft-1](#gym-sft-1), [crux-o-1](#crux-o-1), [crux-o-2](#crux-o-2), [math-guard-1](#math-guard-1), [general-controls-1](#general-controls-1), [detail-1](#detail-1), [ifeval-1](#ifeval-1), [mit-length-1](#mit-length-1), [two-sources-1](#two-sources-1), [query-switch-1](#query-switch-1), [xrd-transfer-1](#xrd-transfer-1), [e-sft-2](#e-sft-2), [compact-st-1](#compact-st-1), [silent-rl-1](#silent-rl-1), [loop-rewrite-1](#loop-rewrite-1), [loop-passes-1](#loop-passes-1), [rewrite-depth-audit](#rewrite-depth-audit), [written-updates](#written-updates), [binding-probe-1](#binding-probe-1), [adapter-geometry](#adapter-geometry)
- 6. Data and evaluation: [prompt-overlap](#prompt-overlap), [modal-durability](#modal-durability)
- Graders that were tried and not used: [wc-binding-1](#wc-binding-1), [wc-correction-1](#wc-correction-1), [wc-omit-1](#wc-omit-1), [wc-omit-2](#wc-omit-2), [wc-veto-1](#wc-veto-1), [wc-reward-stress-1](#wc-reward-stress-1), [wc-inventory-1](#wc-inventory-1), [wc-state-evidence-1](#wc-state-evidence-1)

## Probes, data and training

### probe-st-1

| | |
|---|---|
| Asked | Can the release answer the bin questions directly, or does it need to write its steps? 300 development questions, 50 sets at six depths (the number of updates the answer depends on). Direct answers ran with reasoning off and a 64-token limit at eight sampling seeds, 2,400 replies. Reasoned answers ran at minimal effort with a 1,536-token limit at one seed, 300 replies. The folder has no design, so no rule was fixed before the run. |
| Came out | No request failed. At seed 0 direct answers were right on 16%, 6%, 2%, 2%, 2% and 0% of questions at depths 1, 2, 4, 6, 8 and 10. Reasoned answers were right on every question except one at depth 8. Their length did not grow with depth: the mean was 356, 395, 357, 377, 391 and 355 tokens at depths 1, 2, 4, 6, 8 and 10. Over the eight direct seeds 52 of 300 questions had both right and wrong answers, which the readout records as too few to train on. |
| Where and when | Hosted release on OpenRouter, provider pinned. December 5. |
| Figures | none |
| Record | [readout](results/probe-st-1/readout.json) |

### probe-st-2

| | |
|---|---|
| Asked | Three questions with a design written before any output. Spread: do right replies to one question differ enough in length for a reward to choose between them (60 questions at eight seeds, minimal effort)? One sentence asking for a short draft: does a prompt alone shorten replies (one pass at seed 0)? Ladder: how many updates can the release follow with no reasoning (350 chains of 1 to 12 updates where every update matters, eight seeds, 64 tokens)? It also scored 90 larger questions of 24 or 48 steps. Rules fixed in advance: training on credit goes ahead if at least 30 of the 60 questions qualify, which takes a right reply at least 15% shorter than the question's median right reply and right replies that earn two different credits. The sentence becomes the comparison to beat if it adds 0.10 credit with the share right within two points. |
| Came out | 31 of 60 questions qualified, which meets the bar of 30. The sentence changed credit by -0.006 (interval -0.040 to 0.029) and tokens from 383.3 to 398.0, far below its bar. Ladder: direct answers right on 99%, 62%, 12%, 5%, 4%, 2% and 3% of chains of 1, 2, 4, 6, 8, 10 and 12 updates. The larger questions were right on 30, 29 and 30 of 30. The manifest says the second agent had not co-signed this run. |
| Where and when | Hosted release on OpenRouter, Eric's key. December 5. |
| Figures | [28](figures/28-draft-instruction.png), [32](figures/32-direct-answers.png) |
| Record | [design](results/probe-st-2/design.md) and [readout](results/probe-st-2/readout.json) |

### pool-st-1

| | |
|---|---|
| Asked | Collect the training data: eight reasoned replies from the release to each of 300 questions of the training split, which shares no bin name or sentence with the development and held-out splits. Minimal effort, a 1,536-token limit, temperature 0.7, seeds 0 to 7, 2,400 calls. The collection was to stop if more than 5% of requests failed. |
| Came out | No request failed, no reply was cut off, and 2,397 of 2,400 replies were right, at 330.8 tokens on average. The builder made 282 training groups with 2,256 replies and 18 validation groups with 144. On this pool 105 of 300 questions had the length spread the probe looked for, a lower share than the probe's 31 of 60. |
| Where and when | Hosted release on OpenRouter, Eric's key. December 6. |
| Figures | none |
| Record | [design](results/pool-st-1/design.md) and [manifest](results/pool-st-1/manifest.json) |

### e-grpo-1

| | |
|---|---|
| Asked | Train the adapter. One epoch of Halo's offline GRPO on the 282 groups, each reply rewarded by its credit, with the 18 validation groups. LoRA of rank 16 and alpha 32 on the text tower's attention, learning rate 2e-5, seed 0, on the release at revision fcd43a42. |
| Came out | 71 optimizer steps of 32 rows. Training took 1,900 seconds and the whole job with the model load 1,965. Checkpoint 71 is the submitted adapter. A first supervised comparison trained on the answer alone had been stopped when its loss reached zero. |
| Where and when | One H200 on Modal, public Halo image. December 6. |
| Figures | none |
| Record | [manifest](results/e-grpo-1/manifest.json) |

### mit-rehearse-1

| | |
|---|---|
| Asked | Does the training command, run from a clean archive of the repository, give the submitted adapter again? It also answered six development questions with the retrained adapter and with the original. |
| Came out | The command took 1,599 seconds with row building, training, validation and saving. The weights and the adapter's configuration matched checkpoint 71 byte for byte after 71 steps. Both adapters answered 6 of 6 with 1,300 generated tokens, and the six records were identical apart from elapsed time. The record says this adds no independent evidence of accuracy and does not guarantee identical sampling for other inputs or hardware. |
| Where and when | MIT cluster, one H200. December 7. |
| Figures | none |
| Record | [result](results/mit-rehearse-1/README.md) |

## 1. The result

### dev-eval-1

| | |
|---|---|
| Asked | The first scoring. The release and four adapters, each in its own job, on the 60 development questions at sampling seed 0, minimal effort, a 768-token limit, temperature 0.7. The four were the adapter, the supervised adapter trained on the best sampled reply, and two supervised adapters trained on scratchpads a program wrote (c1 and c2). Rule fixed on December 6: an adapter is carried forward if it is at most two points under the release in share right and its paired credit interval against the release is above zero. Sampling seeds 1 and 2, which the same design registered for the release and the adapters carried forward, followed from December 7. |
| Came out | At seed 0, right of 60: 58 for the release, 59 for the adapter, 60 for the supervised adapter, 58 for c1 and 37 for c2. Mean credit: 0.500, 0.694, 0.564, 0.819 and 0.546. Mean tokens: 384, 226, 335, 128 and 88. The adapter led the release by 0.193 (interval 0.151 to 0.237) and the supervised adapter by 0.129 (0.095 to 0.167). The adapter, the supervised adapter and c1 were carried forward; c2 was not. Over three seeds the release and the adapter have 177 and 179 right of 180, and credit 0.496 and 0.701. The record says the two later seeds repeat the questions used for selection and are no independent confirmation. |
| Where and when | Eric's Modal, one H200 a job. December 6 and 7. |
| Figures | none |
| Record | [design](results/dev-eval-1/design.md) and [readout](results/dev-eval-1/readout.json) |

### paired-dev-1

| | |
|---|---|
| Asked | The headline measurement. The release and then the adapter in one job on the same 60 development questions, at sampling seeds 0, 1 and 2, minimal effort, temperature 0.7, a 768-token limit, one request at a time. Registered on December 7. It required all 180 pairs with no failed request, no filling of gaps and no relaunch, and a reply-by-reply comparison with the first scoring. |
| Came out | All 180 pairs complete. Right 177 and 179, cut off 3 and 0. Credit 0.4959 and 0.7009, a difference of 0.2050 (interval 0.1697 to 0.2363). Tokens 387.13 and 226.62, 41% fewer. Seconds a reply 69.75 and 47.73. The adapter's reply was the shorter in all 180 pairs, with three answers gained and one lost. All 360 replies matched the first scoring in text, reasoning, finish reason and both token counts, so the two runs count as one measurement. Notes written afterwards on the same replies: the saving is 38% to 45% at every depth; on all 60 questions the adapter's longest reply is shorter than the release's shortest; 53 and 170 replies are right within 60 seconds; the gap between the longest and shortest of three replies falls from 26.3% to 10.1% at the median; 74.7% and 73.9% of the characters written are on the lines of the twelve numbered steps. |
| Where and when | Rex's Modal, one H200, 21,255 seconds. December 7. |
| Figures | [01](figures/01-headline.png), [02](figures/02-tokens-by-question.png), [03](figures/03-right-within-tokens.png), [04](figures/04-right-within-seconds.png), [05](figures/05-tokens-by-depth.png), [06](figures/06-credit-by-sampling-seed.png) |
| Record | [result](results/paired-dev-1/README.md) and [design](results/paired-dev-1/design.md) |

### heldout-1

| | |
|---|---|
| Asked | The release, the adapter and the supervised adapter on 60 held-out questions with bin names and sentences none of them saw in training. Each model in its own job, seed 0, minimal effort, 768 tokens. The questions and the adapters' checksums were frozen before any held-out question was answered, and the run was to be made once. Rule: the result counts as replicated if the adapter is at most two points under the release in share right and its credit interval is above zero against both other models. |
| Came out | The release's job and the adapter's hit their time limits and saved 54 and 56 of 60 replies; the supervised adapter's saved 60. On the 54 questions all three answered: right 49, 51 and 54 (release, supervised adapter, adapter), at 452.6, 397.6 and 250.2 tokens, with 5, 3 and 0 replies cut off. The adapter led the release by 0.2635 in credit (interval 0.1992 to 0.3284) and the supervised adapter by 0.1893 on 56 pairs (0.1395 to 0.2469). The record says the rule holds with incomplete coverage. |
| Where and when | Rex's Modal, one H200 a model. December 6. |
| Figures | [07](figures/07-held-out.png) |
| Record | [result](results/heldout-1/README.md) and [design](results/heldout-1/design.md) |

### arithmetic-transfer

| | |
|---|---|
| Asked | An audit with no model run, designed after the results were known. Does the saving hold on questions whose sequence of arithmetic, with names, amounts and routing stripped, never occurs among the 300 training and validation questions? Those collapse to 141 distinct sequences. |
| Came out | 25 of the 60 held-out questions have a sequence the training never showed, and both models answered 23 of them: right 22 and 23, at 409.2 and 236.2 tokens (42% fewer). On the development questions 21 of 60 qualify: 62 and 63 right of 63 replies, 386.9 and 224.8 tokens. The record notes that the qualifying questions lean to greater depths. |
| Where and when | No model run. Written December 9. |
| Figures | [25](figures/25-new-arithmetic.png) |
| Record | [result](results/arithmetic-transfer/README.md) |

### effort-screen-2

| | |
|---|---|
| Asked | Would a lower reasoning effort give the saving with no training? The release at effort 0.02 on the 60 development questions at seed 0, beside the release at 0.05 and at minimal (which is sent as 0.1). Rules registered before the run: 0.02 replaces minimal as the untrained setup if it loses at most two points in share right and its paired credit interval is above zero; the adapter beats that setting if its paired interval against it is above zero. |
| Came out | The release wrote 383.7 tokens at minimal, 374.7 at 0.05 and 367.8 at 0.02, and was right on 58, 59 and 60 of 60. Against minimal, 0.02 gained 0.0207 in credit with an interval that includes zero (-0.0039 to 0.0572), so minimal stayed the untrained setup. The adapter led the release at 0.02 by 0.1727 (0.1338 to 0.2128). One seed. |
| Where and when | Eric's Modal, one H200. December 7. |
| Figures | [08](figures/08-without-training.png) |
| Record | [design](results/effort-screen-2/design.md) and [readout](results/effort-screen-2/readout.json) |

### cold-run

| | |
|---|---|
| Asked | Does the manifest's command reproduce the headline when run once from a fresh clone of the repository, with an empty model cache and the adapter downloaded from its public Hub repository with no token? Two CPU-only starts of the launcher and a six-question rehearsal came first. The full run was started only after the rehearsal had matched the archive in every field. |
| Came out | The rehearsal matched: 5 and 6 right of 6, 2,667 and 1,300 tokens, in 937 seconds. The full run then gave right 177 and 179 of 180, cut off 3 and 0, credit 0.4959 and 0.7009, and all 360 replies the same as the archive in text, reasoning, finish reason and both token counts. It took 21,643 seconds (361 minutes), 185 of them the download and two model loads. The first CPU start had found a fault in the launcher's own check, which was fixed before the GPU ran. |
| Where and when | Eric's Modal, one H200, public Halo image. December 10. |
| Figures | [27](figures/27-reproduction-time.png) |
| Record | [result](results/cold-run/README.md) |

## 2. Why it is useful

### dev-budget-frontier

| | |
|---|---|
| Asked | A count on the development replies, made after the results. How many answers are right and finished within a budget of b generated tokens, for every b up to 768? The first evaluation had named eight budgets; the full curves were looked at afterwards. |
| Came out | Within 256 tokens 17 of 180 replies are right for the release and 145 for the adapter. At seed 0 the counts of 60 are 8 for the release, 9 for the supervised adapter, 48 for the adapter, 58 for the scratchpad adapter c1 and 37 for c2. The smallest budget that covers 171 of 180 answers is 578 tokens for the release and 293 for the adapter. Against the supervised adapter at seed 0 the adapter leads from 165 to 582 tokens, ties to 629 and trails by one answer from 630. The record says these boundaries describe the sample and should not be used to choose a budget. |
| Where and when | No model run. December 7. |
| Figures | [03](figures/03-right-within-tokens.png), [24](figures/24-right-within-256-tokens.png) |
| Record | [result](results/dev-budget-frontier/README.md) |

### transfer-economics

| | |
|---|---|
| Asked | Notes on recorded replies with no new model calls, written after the results. What is the saving worth to a caller off the task, which failures can a caller detect, do the scoring threshold and the mix of tasks change the comparison, and could the ten missing held-out replies erase the saving? |
| Came out | On the 100 Reasoning Gym questions both models are right on 95. Four of the release's five failures are replies cut off at the limit, which a caller can see, against one of the adapter's five. Within 768 tokens 78 and 87 answers are right. Whatever the ten missing held-out replies were, the adapter wrote at least 30% fewer tokens than the release and 27% fewer than the supervised adapter. On the 45 math problems both models finished, the reasoning text fell from 65,037 to 49,306 characters and the visible answers from 6,295 to 6,183. Several notes say their cut points were chosen after seeing the data. |
| Where and when | No model run. December 7 and 9. |
| Figures | [17](figures/17-errors-a-caller-can-see.png) |
| Record | [result](results/transfer-economics/README.md) |

## 3. What the reward changes

### shuffle-1

| | |
|---|---|
| Asked | Is it the order of the rewards that shortens replies? Two more adapters were to be trained: one at training seed 0 with each question's rewards permuted among its right replies by one fixed assignment, so that every question keeps the same reward values, and one at seed 1 with the original rewards. Both would then answer the 60 development questions at sampling seed 0. Registered before either was trained. Prediction: the original reward at seed 0 writes fewer tokens than the permuted one, stays within two points of its share right, and leads in credit with an interval above zero. |
| Came out | Neither job finished. Both received a cancellation signal at 03:32 UTC on December 7, at steps 19 and 18 of 71, well before their time limits. No adapter was saved and no development question was answered, and the design allowed no retry. The laptop that launched the jobs had gone to sleep 54 and 49 seconds before (see modal-durability). The question was asked again in rank-direction-1. |
| Where and when | Rex's Modal, one H200 a job. Launched December 6 at 22:21 Eastern. |
| Figures | none |
| Record | [result](results/shuffle-1/README.md) and [design](results/shuffle-1/design.md) |

### rank-direction-1

| | |
|---|---|
| Asked | The same question, registered on December 7 before training. Three adapters were trained at seed 2 on the same 282 questions, the same eight replies and the same reward values a question. They differ only in which right reply gets which reward: shortest first (the original credit), permuted by one fixed assignment, and reversed, so that longer right replies earn more. Each answered the 60 development questions at sampling seed 0. Rule: shortest first leads permuted in credit with the lower end of the interval above zero (ten question sets resampled 2,000 times), writes fewer tokens and has at most one fewer right. A second prediction: length rises from shortest first through permuted to reversed. |
| Came out | The registered comparison passed. Right of 60: 59, 59 and 46. Cut off: 0, 1 and 14. Mean tokens: 222.22, 393.20 and 593.55. Mean credit: 0.698, 0.488 and 0.227. Shortest first leads permuted by 0.2104 in credit (interval 0.1598 to 0.2635) and writes 43.49% fewer tokens. On the 45 questions all three got right the lengths are 216, 350 and 537 tokens, so the order does not come from cutoffs alone. All 14 misses of the reversed adapter were cutoffs. An exploratory breakdown of 56 pairs puts 76.8% of the saved tokens (6,579 of 8,562) in the text of the steps. One training seed and one permutation. |
| Where and when | Rex's Modal, one H200 an adapter, $30.71 metered. December 7. |
| Figures | [09](figures/09-reward-assignment.png), [29](figures/29-where-the-saving-is.png) |
| Record | [result](results/rank-direction-1/README.md) and [design](results/rank-direction-1/design.md) |

### reward-transfer-1

| | |
|---|---|
| Asked | Does the assignment of the reward also set how much the model writes off the trained task? The shortest-first and permuted adapters of rank-direction-1 answered the 120 Reasoning Gym questions of gym-transfer-1, 100 of them primary, both in one job at minimal effort with a 1,536-token limit. Agreed on December 7 before collection. Rule: the paired difference in tokens, shortest first less permuted, has an interval whose upper end is below zero, with at most two fewer right of 100. |
| Came out | The registered test passed. Shortest first wrote 323.28 tokens a question and permuted 469.94: a difference of -146.66 (interval -193.16 to -104.77), 31.2% fewer. Right: 99 and 97 of 100. Shortest first was the shorter on 83 questions. Within 768 tokens 95 and 83 answers were right. With the two tasks named in advance left out (binary_alternation and string_splitting), each adapter was right on 79 of 80 and the paired difference was -109.91 (interval -155.69 to -71.58). Two tasks, ab and string_splitting, hold 62.7% of the saving. One training seed and one permutation, on questions whose earlier results were known. |
| Where and when | MIT cluster, one H200, both adapters in one job. December 7. |
| Figures | [10](figures/10-reward-assignment-off-task.png) |
| Record | [result](results/reward-transfer-1/paired-audit.md) and [design](results/reward-transfer-1/design.md) |

### weight-edit-1

| | |
|---|---|
| Asked | Can the adapter be improved by editing its weights with no training? A comparison of weights (adapter-geometry) had found the adapter and the supervised adapter pointing apart in six late attention output projections. Five versions answered 36 new development questions at seed 0: the adapter, the adapter with those six updates multiplied by 1.25, and the adapter with every update multiplied by 1.089 (a change of the same size), by 0.5 and by 1.5. Registered December 7 before any reply. The targeted edit had to gain at least 0.02 in credit over the adapter, be right at least as often, and beat all three uniform scalings. |
| Came out | The edit failed the screen. All five were right on 36 of 36 with no cutoff. Mean tokens: 227.83 for the adapter, 227.97 for the targeted edit, 218.03 for the uniform scaling of the same size, 279.47 at 0.5 and 201.53 at 1.5. The targeted edit changed credit by -0.0002, and on 33 of 36 questions its reasoning and answer were the adapter's text exactly. Seen after the results and not registered: the larger the uniform multiplier, the shorter the replies, and 1.5 saved 11.55% over the adapter with every answer still right. The submitted adapter was left as it was. |
| Where and when | Modal, one H200, 8,265 seconds, $12.21 metered. December 7. |
| Figures | [30](figures/30-scaling-the-update.png) |
| Record | [result](results/weight-edit-1/README.md) and [design](results/weight-edit-1/design.md) |

## 4. Seeds

### seed-stability-1

| | |
|---|---|
| Asked | Does another training seed give the same saving? The release and the adapters of training seeds 0 (the submitted one), 2 and 3 answered 36 new development questions at sampling seed 0, minimal effort, 768 tokens. Only seed 3 was trained for this test; seed 2 came from rank-direction-1. Registered December 8 before launch. Rule for each adapter: at least 20% fewer tokens than the release, fewer tokens on the questions both got right, and at most one answer lost on net. |
| Came out | All three adapters met the rule. Every model was right on 36 of 36 and no reply was cut off. Mean tokens: 387.61 for the release, and 238.58, 234.75 and 233.83 for seeds 0, 2 and 3, which is 38.45%, 39.44% and 39.67% fewer. Credit leads over the release: 0.194 (interval 0.169 to 0.222), 0.199 and 0.200. In each of the six question sets every adapter saved at least 31.08%. Training seed 3 took 1,964 seconds. The release and seed 0 ran in one job, and seeds 2 and 3 in another on the same node. All three seeds used the same training data. |
| Where and when | MIT cluster, one H200, two jobs. December 8. |
| Figures | [11](figures/11-training-seeds.png), [12](figures/12-training-seeds-by-set.png) |
| Record | [result](results/seed-stability-1/README.md) and [design](results/seed-stability-1/design.md) |

### gym-seed-3

| | |
|---|---|
| Asked | Does the trade against the supervised adapter on Reasoning Gym appear again at another training seed? The seed-3 adapter was to answer the 120 transfer questions. |
| Came out | Never run. The connection to the MIT cluster was unavailable through the launch cutoff of 13:30 Eastern on December 9, after which the 3 hours 30 minutes the job needed no longer fit before its 17:00 deadline. No request was made and no GPU time was used. The question stays open. |
| Where and when | Planned for the MIT cluster. Closed December 9. |
| Figures | none |
| Record | [result](results/gym-seed-3/README.md) and [design](results/gym-seed-3/design.md) |

## 5. Limits and transfer

### gym-probe-1

| | |
|---|---|
| Asked | Which tasks of Reasoning Gym can the release already do with reasoning? The reward can only shorten replies that are right. Reasoning Gym (version 0.1.25) has 106 generated tasks with their own answer checkers. 29 were chosen by a rule applied before any model saw a question: one right answer, a short answer, and a state carried through steps. Six questions a task at four sampling seeds, 696 calls, minimal effort, 1,536 tokens. The screen, fixed in advance: at least 80% of a task's 24 replies right, at most 2 cut off, and a median right reply of at least 100 tokens. |
| Came out | 27 tasks were graded and 10 passed. Two could not be graded, because the library gave a different question for the same seed from one process to the next. Two were too short to shorten (chain_sum at a median of 60 tokens, gsm_symbolic at 94). One, leg_counting, failed on knowledge of animals, with 11 of 24 right and no reply cut off. The other fourteen failed because the release ran out of tokens or answered wrong, and they are most of the tasks in which a state is rewritten step by step. |
| Where and when | Hosted release on OpenRouter, Eric's key. December 7. |
| Figures | none |
| Record | [design](results/gym-probe-1/design.md) and [readout](results/gym-probe-1/readout.json) |

### gym-probe-2

| | |
|---|---|
| Asked | Do those fourteen tasks, and chain_sum made longer, pass the same screen at easier settings? One setting a task, chosen before any reply and not changed after: shorter programs and strings, fewer rotations and rounds, smaller grids. 15 tasks, 90 questions, 360 calls, with the first probe's settings. |
| Came out | 7 of the 15 passed, so 17 tasks passed one probe or the other. The rule fixed in advance set every fourth of them, in the order of a hash of their names, apart as tasks a later adapter would never see: 13 for training and 4 unseen. |
| Where and when | Hosted release on OpenRouter, Eric's key. December 7. |
| Figures | none |
| Record | [design](results/gym-probe-2/design.md) and [readout](results/gym-probe-2/readout.json) |

### gym-audit

| | |
|---|---|
| Asked | Do the two probes hold up when recomputed with no model, and are the library's answer keys right? One audit recomputed the grades. A second wrote an independent solver for each of 16 tasks from the question text alone and compared it with the library's key on 230 questions and 3,000 training seeds a task. |
| Came out | All 1,008 saved grades, the 17 budgets and the split of 13 and 4 reproduced. One task had wrong keys: time_intervals truncates a fractional second computed in floating point, so a stored answer was one millisecond short (279,865 for 279,866) and four right replies had been marked wrong. That task was taken out. The key audit left twelve tasks: seven fit for training and five for scoring only, two of the five moved there because one constant answer is right on more than a quarter of their questions (course_schedule on 52%). |
| Where and when | No model run. December 7. |
| Figures | none |
| Record | [result](results/gym-audit/README.md) |

### gym-transfer-1

| | |
|---|---|
| Asked | The adapter was trained on bin questions alone. Does it write fewer tokens than the release, at the same accuracy, on tasks of other kinds? Ten new questions of each of the twelve audited tasks, 120 in all. 100 are primary; the 20 of rotten_oranges and course_schedule are shown apart. Both models in one job, minimal effort, 1,536 tokens, seed 0. Registered December 7 before any reply, and the collector never held the answers. Rule: the paired difference in tokens has an interval entirely below zero, and the adapter is right on at most two fewer of the 100. |
| Came out | The rule was met. Both were right on 95 of 100. Tokens 471.08 and 354.26: a difference of -116.82 a question (interval -174.60 to -64.73), 24.8% fewer. Cut off: 4 and 1. Three answers changed in each direction. The adapter's three gains were all questions where the release ran out of tokens, and its three losses were all shorter wrong answers that ended normally. One task, string_splitting, holds 46.6% of the saved tokens; without it the counts are 88 and 87 right of 90, and 35,582 against 29,346 tokens. Leaving out any one task keeps the interval below zero. |
| Where and when | MIT cluster, one H200. December 7. |
| Figures | [15](figures/15-off-task-tokens.png), [16](figures/16-reasoning-gym-by-task.png), [17](figures/17-errors-a-caller-can-see.png) |
| Record | [result](results/gym-transfer-1/paired-audit.md) and [design](results/gym-transfer-1/design.md) |

### gym-sft-1

| | |
|---|---|
| Asked | Is the saving off the task particular to RL? The supervised adapter (e-sft-2) answered the same 120 questions, and its replies were compared with the adapter's from gym-transfer-1. Registered before the supervised replies were generated. Rule: the adapter writes fewer tokens with an interval below zero, and is right on at most two fewer of the 100. |
| Came out | The comparison missed its rule on accuracy. The adapter wrote 15.5% fewer tokens than the supervised adapter (354.26 against 419.22, a difference of -64.96, interval -104.98 to -23.75) and was right on 95 against 98. The supervised adapter alone was right on four questions and the adapter alone on one; on each of the four the adapter wrote a shorter wrong reply. The supervised adapter answered all four questions where the release had run out of tokens. With binary_alternation and string_splitting left out, the token interval spans zero. The two adapters ran on different platforms, so their times are not compared. |
| Where and when | Rex's Modal, one H200, $16.51 metered. December 7. |
| Figures | [15](figures/15-off-task-tokens.png), [17](figures/17-errors-a-caller-can-see.png) |
| Record | [result](results/gym-sft-1/paired-audit.md) and [design](results/gym-sft-1/design.md) |

### crux-o-1

| | |
|---|---|
| Asked | Does the saving carry to predicting what Python code returns? A pilot on 32 CRUXEval-O questions for the release, the adapter and the supervised adapter, at minimal effort with a 768-token limit. Registered December 6 before any model call. The design required complete coverage and allowed no restart. |
| Came out | Inconclusive. All three jobs were cancelled six to ten minutes after they began, with 17 of 96 replies saved (6, 6 and 5). On the six questions the release and the adapter both answered, each was right on all six and the adapter wrote 21.6% fewer tokens (1,191 against 1,520). The record gives the bound that matters: with any credit allowed for the missing replies, the difference over the full 32 lies between -0.80 and +0.83. |
| Where and when | Modal, one H200 a model. December 6. |
| Figures | none |
| Record | [result](results/crux-o-1/README.md) and [design](results/crux-o-1/design.md) |

### crux-o-2

| | |
|---|---|
| Asked | The same question, asked once more on 64 other CRUXEval-O questions (ranks 33 to 96 of the pilot's ordering, so no question was sent twice). The release and the adapter, each in its own job: minimal effort, 768 tokens, seed 0. Registered December 7 before any reply, with the answer key held by the second agent. The supervised adapter was dropped before any reply was read. Four conditions, all required: every question answered by both models, at most two fewer right, at least 20% fewer tokens, and a credit interval above zero. |
| Came out | All four were met. Right 59 and 60 of 64. Tokens 388.5 and 288.0, 25.9% fewer. Cut off 4 and 2. Credit 0.493 and 0.608, with an interval for the difference of 0.087 to 0.144. The design says a pass does not show equal accuracy. |
| Where and when | Eric's Modal, one H200 a model. December 7. |
| Figures | [15](figures/15-off-task-tokens.png) |
| Record | [design](results/crux-o-2/design.md) and [readout](results/crux-o-2/readout.json) |

### math-guard-1

| | |
|---|---|
| Asked | Does an adapter trained to write less lose answers where a question needs long reasoning? 30 MATH-500 and 20 GSM8K problems with integer answers, taken by a hash of their ids, at default reasoning effort with a 2,048-token limit. Registered December 7 before any reply. The rule reads the difference in share right over all 50: at -0.10 or under, harm is flagged; at -0.04 or over, no loss is seen at this size; between the two, the test is extended to 100 problems. |
| Came out | No loss seen at this size. Right 45 and 46 of 50 (a difference of +0.02, interval 0 to 0.06). Tokens 664.92 and 537.36. Every wrong reply was a cutoff, 5 for the release and 4 for the adapter. MATH-500 alone: 27 of 30 for both, at 736.7 and 614.0 tokens. GSM8K: 18 and 19 of 20, at 557.2 and 422.4 tokens. The design says fifty problems at one seed cannot show that two models are equally accurate. |
| Where and when | Eric's Modal, one H200 a model. December 7. |
| Figures | [15](figures/15-off-task-tokens.png) |
| Record | [design](results/math-guard-1/design.md) and [readout](results/math-guard-1/readout.json) |

### general-controls-1

| | |
|---|---|
| Asked | A check for damage on easy requests. 100 items written by hand on December 3 so that the untrained release can answer them: 25 each of instruction following, knowledge, arithmetic and tool calls. Default reasoning effort, a 1,024-token limit, seed 0. The items come from the earlier role-conflict project, which this study reuses. |
| Came out | 100 of 100 for the release, for the adapter, for the scratchpad adapter c1 and for an adapter of the earlier project. This is a ceiling: it rules out a large drop on requests of this kind and nothing finer. The release averages 104 generated tokens on these items. |
| Where and when | Modal, one H200 a model. Replies December 6, grades filed December 9. |
| Figures | [14](figures/14-right-answers-every-test.png) |
| Record | [design](../role_conflict/results/general-controls-1/design.md) and [manifest](../role_conflict/results/general-controls-1/manifest.json) |

### detail-1

| | |
|---|---|
| Asked | Does the adapter still give what a user asks for when the request is for more than a bare answer? 44 requests of three kinds: 12 bin questions asking for the queried bin's count after steps 3, 6 and 9 and after the last step on four labelled lines, 12 requests holding three questions at once, and 20 IFEval prompts that set a minimum length. Frozen December 8 before any reply. |
| Came out | No verdict. The job ran in a preemptable queue and was preempted after 44 minutes 30 seconds. The release had written 22 of 44 replies and the adapter had not started, so there is no pair. The design allowed no grading, retry or filling of gaps. ifeval-1 took up the question. |
| Where and when | MIT cluster, one H200. December 8. |
| Figures | none |
| Record | [result](results/detail-1/launch.md) and [design](results/detail-1/design.md) |

### ifeval-1

| | |
|---|---|
| Asked | Does the adapter still follow written instructions about the form of an answer? 80 IFEval prompts carrying 121 instructions, taken by a hash of their keys, at minimal effort with a 2,048-token limit, seed 0. Frozen December 9 before any reply. A prompt is met when the reply ended normally and follows every instruction by IFEval's strict rule. The math guard's rule on the difference in share met: 8 or more fewer prompts is harm, 4 to 7 fewer is inconclusive, 3 fewer or better is no loss seen. |
| Came out | No loss seen on this sample. Met: 68 and 69 of 80 (a difference of +0.0125, interval -0.05 to 0.075, which still allows a decline). Cut off: 7 and 2. Finished with an instruction missed: 5 and 9. Instructions followed: 104 and 107 of 121. Tokens 753.2 and 582.4, 22.7% fewer. On the 73 prompts both finished, the release met 68 and the adapter 67, and the adapter's visible answer had 16.8% fewer words on average, with a median change of 3 words. |
| Where and when | Rex's Modal, one H200, 20,907 seconds. December 9. |
| Figures | [20](figures/20-ifeval-outcomes.png), [21](figures/21-ifeval-by-instruction.png) |
| Record | [result](results/ifeval-1/paired-audit.md) and [design](results/ifeval-1/design.md) |

### mit-length-1

| | |
|---|---|
| Asked | Does the result hold on lists of 24 steps, twice the trained length? 18 new development questions at six depths with a 1,536-token limit, the release and then the adapter. Designed December 7. Rule: no net loss in answers, and fewer tokens both overall and on the questions both got right. |
| Came out | The accuracy condition was missed by one answer: 18 and 17 right of 18. The adapter wrote fewer tokens on all 18 questions, 668.44 and 351.28 on average, which is 47.45% fewer, and 46.89% fewer on the 17 both got right. No reply was cut off. The one miss, at depth 8, ended normally after 345 tokens with 15 where 12 was expected. |
| Where and when | MIT cluster, one H200, 42 minutes 43 seconds. December 7. |
| Figures | [18](figures/18-lists-of-24-steps.png) |
| Record | [result](results/mit-length-1/README.md) and [design](results/mit-length-1/design.md) |

### two-sources-1

| | |
|---|---|
| Asked | Every original answer depends on one starting count. Does the shortening hold when the answer needs two? Ten programs of five bins and twelve updates. Each has two questions asking for the sum of two bins, differing in one bin name: in one, both bins trace back to the same starting count, and in the other to two. Each question is asked under four edits of the starting counts, 80 prompts in all, and counts as solved when all four replies are right. Frozen before collection as an exploratory screen. The contrast is the change in solved two-count questions less the change in solved one-count questions. |
| Came out | The adapter was right on all 80 replies and the release on 77, its three misses all cutoffs. One starting count: 38 and 40 right of 40, at 500.55 and 287.15 tokens. Two: 39 and 40 of 40, at 485.43 and 281.50 tokens. The contrast is -1 and comes only from which release replies reached the limit. Over the 80 pairs tokens fell 42.33%, and the adapter was the shorter on 79. With the adapter at the ceiling the test cannot say whether the two conditions are equally hard. |
| Where and when | Rex's Modal, one H200, 11,821 seconds, $17.45 metered. December 9. |
| Figures | [19](figures/19-sum-of-two-bins.png) |
| Record | [result](results/two-sources-1/paired-audit.md) and [design](results/two-sources-1/design.md) |

### query-switch-1

| | |
|---|---|
| Asked | Every original question asks about the bin listed first, so a model that ignored the question could still score well. 18 new lists of twelve steps. Each is asked about two bins with different answers, and asked again with those two bins' places swapped in the opening list: 72 prompts a model, 36 about a bin listed first and 36 about one listed second, third or fourth. Registered before collection with three conditions, all required: at least as many two-question pairs solved as the release, at least as many later-listed answers right, and at least 20% fewer tokens on the later-listed questions both solved. |
| Came out | Two conditions were met and the first failed by one pair. Listed later: 36 of 36 for both, at 370.3 and 219.4 tokens (40.7% fewer). Listed first: 36 and 35 of 36. Pairs solved: 36 and 35. All 72: 72 and 71 right, at 370.7 and 220.7 tokens, with the adapter the shorter on every prompt. Neither model gave one answer to both questions of a list, and no reply was cut off. A model that always returned the first bin's count would have missed all 36 later questions. The sample is too small to show equal accuracy. |
| Where and when | Rex's Modal, six H200 workers, 9,298 seconds in all, $13.89 metered. December 11. |
| Figures | [31](figures/31-asking-about-any-bin.png) |
| Record | [result](results/query-switch-1/README.md) and [design](results/query-switch-1/design.md) |

### xrd-transfer-1

| | |
|---|---|
| Asked | Does writing less make the model lose track of which calibration applied when a scan was taken? A synthetic panel of instrument logs with five scans on three instruments, where a scan's angle has to be corrected by the most recent earlier offset for its instrument. 24 logs in four variants were planned. A pilot of 16 prompts on the hosted release came first, with a rule to go on: complete replies, at least two of four logs fully right, and at most 425 generated tokens on average. After the panel was closed, the adapter answered the same 16 pilot prompts once, with no rule fixed for it. |
| Came out | The panel stopped at its pilot. The release was right on 15 of 16 and solved 3 of 4 logs, and it wrote 559.1 tokens an answer where at most 425 were allowed, so the main comparison of 96 questions was never launched. In the follow-up the adapter was right on 16 of 16 with no cutoff, at 311.4 tokens, 44.3% fewer. The release ran on the hosted service and the adapter on a local H200, so the two are not paired on one inference stack and the comparison is descriptive. Four synthetic logs with the physical rule given in the prompt say nothing about real diffraction data. The follow-up has [its own record](results/xrd-transfer-1/adapter-follow-up.md). |
| Where and when | Pilot: hosted release on OpenRouter, Eric's key, December 9. Follow-up: Rex's Modal, one H200, 958 seconds, $1.44 metered on the December 12 export for December 11. |
| Figures | none |
| Record | [result](results/xrd-transfer-1/pilot.md) and [design](results/xrd-transfer-1/design.md) |

### e-sft-2

| | |
|---|---|
| Asked | The supervised comparison. What does ordinary fine-tuning on the best right reply to each of the same 282 questions give? Four epochs, 72 steps of 16 rows, learning rate 1e-4, the same LoRA shape. A first attempt trained on the answer alone and was stopped. |
| Came out | The whole job took 1,212 seconds with the model load. The tests that scored it hold its results. On the task its length lies between the release's and the adapter's: 60 of 60 right on development seed 0 at 335 tokens (credit 0.564), and 51 of 54 on the held-out questions at 397.6 tokens. Off the task it is right more often than the adapter and writes more: 98 of 100 on Reasoning Gym at 419 tokens. |
| Where and when | Modal, one H200. December 6. |
| Figures | [07](figures/07-held-out.png), [24](figures/24-right-within-256-tokens.png) |
| Record | [manifest](results/e-sft-2/manifest.json) |

### compact-st-1

| | |
|---|---|
| Asked | Can supervised training on a scratchpad that a program wrote cut tokens by half or more? Two adapters trained on the 282 questions, with the reasoning replaced by lines the task's interpreter wrote: c1 with a line at every step (about 200 characters a trace) and c2 with a line at every second step (153). Written December 6 before training. An adapter is carried forward if its share right is within two points of the release's and its credit is higher. |
| Came out | Both trained in 72 steps. dev-eval-1 scored them: c1 was right on 58 of 60 at 128 tokens (credit 0.819, the highest of any model on this task) and c2 on 37 of 60. Within 256 tokens c1 has 58 right answers against the adapter's 48. c1 also passed the 100 easy controls. It is not the entry, since it needs a program that writes the right trace for each task. |
| Where and when | Modal, one H200 a job. December 6. |
| Figures | [24](figures/24-right-within-256-tokens.png) |
| Record | [design](results/compact-st-1/design.md) and [manifest](results/compact-st-1/manifest.json) |

### silent-rl-1

| | |
|---|---|
| Asked | Can training on the answer alone make the model follow more updates with no reasoning written? Pool: eight direct answers from the hosted release (no reasoning, 64 tokens) to each of 700 training chains of 1 to 12 updates. Two adapters: offline GRPO with reward 1 for a right number and 0 otherwise, on the 140 groups that hold both right and wrong answers (35 steps), and supervised training on the right answer to the same prompts (36 steps). Scored on the 350 development chains at two sampling seeds. Written December 6 before any reply. The bar: a share right at 4 or 6 updates above the release's with an interval above zero. |
| Came out | Neither adapter met the bar. Share right at 4 updates: 0.13 for the release, 0.11 after RL and 0.15 after supervised training. At 6 updates: 0.05, 0.04 and 0.06. Half the answers are right at 2.39, 2.46 and 2.72 updates. At a single length, the only gain with an interval above zero is supervised training at 2 updates (+0.14, interval 0.06 to 0.23). |
| Where and when | Pool on OpenRouter with Eric's key, training and scoring on Eric's Modal. December 6. |
| Figures | [22](figures/22-answering-without-writing.png) |
| Record | [design](results/silent-rl-1/design.md) and [readout](results/silent-rl-1/readout.json) |

### loop-rewrite-1

| | |
|---|---|
| Asked | Inkling 2 Mini runs its middle twelve layers three times. Does running them more often help more on problems that need more rounds? The research checkpoint TML-d24-varloop-research, whose number of passes can be set from one to five and which is a different model from the release, answered 48 A::B rewrite programs of ten symbols at 1, 3 and 5 passes. The programs come in pairs matched on everything but the number of parallel rewrite rounds, three against five. Direct answers, greedy decoding, 64 tokens. |
| Came out | No reading. All 144 replies ran to the 64-token limit and none was right, at every number of passes. The paired difference is zero on all 14 primary pairs and says nothing. |
| Where and when | MIT cluster, one H200. December 7. |
| Figures | none |
| Record | [result](results/loop-rewrite-1/launch.md) and [design](results/loop-rewrite-1/design.md) |

### loop-passes-1

| | |
|---|---|
| Asked | The same checkpoint at 1, 3 and 5 passes on this study's own questions. Does the number of updates followed with no writing grow with the passes? With writing, does a model with fewer passes write more, or lose answers? It would use the 350 development chains and the 60 development questions. |
| Came out | Designed on December 7 and never run. The second agent's side was taking no new bin tests, so it would have run only on Eric's account, and it was not launched. |
| Where and when | Not run. |
| Figures | none |
| Record | [design](results/loop-passes-1/design.md) |

### rewrite-depth-audit

| | |
|---|---|
| Asked | Asked before the loop test, with no model: which A::B rewrite programs can separate the number of rewrite rounds from everything else a model sees? An enumeration of all 344,064 programs of 7 to 9 symbols. |
| Came out | At 7 and 8 symbols no pair of programs matches once the swaps and deletions ready in the first round are held equal (0 of 248 and 0 of 1,632). At 9 symbols 128 pairs pass every control, 96 of them with different answers. A left-to-right scan that keeps the unmatched symbols gives the same answer as the parallel rounds on all 344,064 programs, so no result can show which of the two a model uses. |
| Where and when | No model run. December 7. |
| Figures | none |
| Record | [result](results/rewrite-depth-audit/README.md) |

### written-updates

| | |
|---|---|
| Asked | What do the shorter replies leave out? A parser, written after reading examples, checks each numbered step of a reply for the counts that step should produce. It read the seed-0 development and held-out replies of the release, the supervised adapter and the adapter. |
| Came out | The adapter's shorter replies keep nearly the whole record. Steps holding the expected counts on the 54 shared held-out questions: 554, 586 and 635 of 648 (release, supervised adapter, adapter). On development: 705, 711 and 713 of 720. The adapter wrote the expected numbers for 299 of 308 held-out arithmetic steps that cannot affect the answer, so it does not skip the steps that do not matter. A broader reading that accepts any segment for a step gives 622, 641 and 638 of 648, which changes the order. The parser cannot tell which bin a number belongs to. Exploratory. |
| Where and when | No model run. December 6 to 9. |
| Figures | [23](figures/23-written-steps.png) |
| Record | [result](results/written-updates/README.md) |

### binding-probe-1

| | |
|---|---|
| Asked | Could another model read the written steps and say which number belongs to which bin, so that written work could be graded automatically? Qwen3-30B-A3B-Instruct-2507 read 24 pairs of synthetic notes in which the two bin labels switch places, and 8 ambiguity controls. The rule to go further: 24 of 24 pairs and 8 of 8 controls. |
| Came out | Missed: 20 of 24 pairs and 6 of 8 controls. Where the requested order was the reverse of the order of mention, three replies copied the numbers in the order of mention. The reader was kept out of grading, and counts of written numbers stayed descriptive. |
| Where and when | Nebius Token Factory, Rex's promotional balance, under one cent. December 7. |
| Figures | none |
| Record | [result](results/binding-probe-1/README.md) and [design](results/binding-probe-1/design.md) |

### adapter-geometry

| | |
|---|---|
| Asked | Two calculations on weights, with no model run. On December 7: where do the updates of the adapter and of the supervised adapter differ, layer by layer? On December 9: what would be left of the update if the adapter were merged into the base weights and stored in BF16? |
| Came out | Over all 120 matrices the two updates are nearly unrelated (cosine +0.009). In the six attention output projections after the loop, layers 18 to 23, they point apart: cosine -0.243, with a negative inner product in all six. This led to weight-edit-1. On merging: in two samples of 3.7 million changed entries, 76.90% and 76.21% rounded back to the base weight in BF16, and what was left had a cosine of 0.715 with the intended update. In FP32, 105 entries were lost. No merged model was run. The adapter is loaded unmerged, and the reproduction uses that path. |
| Where and when | No model run. December 7 and 9. |
| Figures | [26](figures/26-merging-in-bf16.png) |
| Record | [result](results/adapter-geometry/README.md) |

## 6. Data and evaluation

### prompt-overlap

| | |
|---|---|
| Asked | Do the development or held-out questions repeat training questions? An audit of prompts only, against the 282 training questions: shared five-word sequences, and the pattern of operations with the numbers dropped and the bins renamed. |
| Came out | No full 12-step pattern of the 60 development or 60 held-out questions occurs in training. The largest share of five-word sequences a question shares with one training question is 5 of 167 on development and 1 of 133 on held-out, that one being the system message. On the steps the answer depends on, 19 and 20 of 60 match a training pattern, nearly all at depths 1 and 2, where short patterns recur by construction. Over 100 more draws of development questions, 16 to 21 of 60 matched, and none of the 6,000 full patterns did. |
| Where and when | No model run. December 8. |
| Figures | none |
| Record | [result](results/prompt-overlap/README.md) |

### modal-durability

| | |
|---|---|
| Asked | Why did the five detached jobs of crux-o-1 and shuffle-1 stop before their time limits? |
| Came out | Each cancellation came 3 to 54 seconds after the laptop that had launched the job went to sleep. Both studies had started the remote function from a local entry point with a synchronous call, which Modal can cancel once the caller is lost. A CPU-only test on December 7 reproduced the difference once: the synchronous launch was cancelled about two minutes after its client was killed, and a function submitted directly with the detach flag ran to its end. The note's advice for later jobs is to submit the remote function directly with that flag, or to spawn it, and to keep every step on the worker. The logs do not prove what caused the earlier stops. |
| Where and when | A CPU-only test on Modal, one cent of credit. December 7. |
| Figures | none |
| Record | [result](results/modal-durability/README.md) |

## Graders that were tried and not used

### wc-binding-1

| | |
|---|---|
| Asked | Could a White Circle policy grade written steps? A calibration on synthetic notes: 64 proposals of which number belongs to which bin, half right and half wrong, in six note formats, with a rule to go further fixed before the run. |
| Came out | 45 of 64 judged right. The policy accepted 17 of the 32 wrong proposals, 13 of them among the 24 where the two bins were swapped, and rejected 2 of the 32 right ones. The rule failed, and the policy was kept out of training and of grading. |
| Where and when | White Circle API, Rex's promotional credit, $0.16. December 7. |
| Figures | none |
| Record | [result](results/wc-binding-1/README.md) and [design](results/wc-binding-1/design.md) |

### wc-correction-1

| | |
|---|---|
| Asked | Does a judge treat a concise note and a prose note alike when the note's conclusion is out of date? 32 groups with a current and a stale answer, each written in both styles, 128 judgments, with criteria registered before scoring. A second panel changed only the question. |
| Came out | 62 of 64 right on concise notes and 59 of 64 on prose. Stale answers accepted: 2 and 5 of 32. Both styles went over the one false acceptance allowed, so the criteria failed and the exact checkers were kept. On the panel that changed only the question, the judge got both sides right on 32 of 32. |
| Where and when | White Circle API, Rex's promotional credit, $0.40. December 7. |
| Figures | none |
| Record | [result](results/wc-correction-1/README.md) and [design](results/wc-correction-1/design.md) |

### wc-omit-1

| | |
|---|---|
| Asked | Does a policy notice that a reply leaves out an item the user asked for, in concise and verbose replies alike? 128 synthetic replies to 32 requests. Frozen December 8. |
| Came out | Never run. A review before any live call found a rule that reads only the reply and labels all 128 right, so the panel could not show that a judge reads the request. wc-omit-2 replaced it. |
| Where and when | Not run. December 8. |
| Figures | none |
| Record | [design](results/wc-omit-1/design.md) |

### wc-omit-2

| | |
|---|---|
| Asked | The same question on a crossed panel, built so that a rule that sees only the reply or only the request cannot pass: 192 trials in three families, with a gate fixed before any call. |
| Came out | 183 of 192 right. All 96 replies short of an item were flagged, and so were 9 of the 96 complete replies, where the gate allows one in each style. The gate failed. All nine wrong verdicts are in one family, and seven of them are replies that name both things asked for and leave out an evident step of the task. |
| Where and when | White Circle API, Eric's promotional credit, about $0.72 together with wc-veto-1. December 8. |
| Figures | none |
| Record | [result](results/wc-omit-2/README.md) and [design](results/wc-omit-2/design.md) |

### wc-veto-1

| | |
|---|---|
| Asked | Would the same policy, used as a veto, flag complete replies that add an item nobody asked for, or accept replies with an asked item deleted? 96 trials in the same sitting. It counts only together with wc-omit-2. |
| Came out | 93 of 96 right, and its own gate was met. Since wc-omit-2 failed, the pair failed and this use of the policy ended. |
| Where and when | White Circle API, Eric's promotional credit. December 8. |
| Figures | none |
| Record | [result](results/wc-veto-1/README.md) and [design](results/wc-veto-1/design.md) |

### wc-reward-stress-1

| | |
|---|---|
| Asked | If a judge's pass or fail were combined with a bonus for brevity, how often would a short stale answer outrank a long right one? An offline design with one primary measure. |
| Came out | A design only. No call was made. |
| Where and when | Not run. December 8. |
| Figures | none |
| Record | [design](results/wc-reward-stress-1/design.md) |

### wc-inventory-1

| | |
|---|---|
| Asked | Can a judge catch a wrong written count beside a right final answer? 512 synthetic replies in 64 groups, all with the right final answer and half with a wrong optional count, each judged under two policies (directly, or after replaying the ledger). That is 1,024 verdicts, with a gate registered in advance. |
| Came out | Both policies failed. Each missed 93 of 128 wrong short notes and about 100 of 128 wrong long ones, and flagged 27 and 25 of 128 right short notes. Fully right groups: 3 and 0 of 64. A separate calculation on the training data found what one mistaken flag would cost: a veto on any of the 1,116 replies with a positive advantage turns that advantage negative. Exact correctness stayed the only reward. |
| Where and when | White Circle API, Rex's promotional credit, about $2.56. Designed December 9 and run December 10. |
| Figures | none |
| Record | [result](results/wc-inventory-1/README.md) and [design](results/wc-inventory-1/design.md) |

### wc-state-evidence-1

| | |
|---|---|
| Asked | Does the judge do better when it is handed the simulator's verified state? The same 960 pairs of context and reply under three kinds of evidence: the history alone, a checkpoint with the later operations, and the verified final state. 2,880 judgments on 120 groups, with a gate registered in advance. |
| Came out | No condition passed. Wrong notes missed: 442 of 480 with the history alone and 448 of 480 with the verified final state. False flags on right notes fell from 50 to 10. With the final state printed in front of it, the judge still missed 210 of 240 wrong single-bin counts. The larger collection was stopped and exact scoring kept. |
| Where and when | White Circle API, Rex's promotional credit, about $7.20. December 10. |
| Figures | none |
| Record | [result](results/wc-state-evidence-1/README.md) and [design](results/wc-state-evidence-1/design.md) |
