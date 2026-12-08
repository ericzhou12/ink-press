# Can Inkling 2 Mini keep track with fewer tokens?

**Preliminary article outline · December 8 · ft-inkling · private working copy**

Team lead: @ericzhou12

Rex and Eric own the final prose. Use this as a section plan alongside the
[writing skeleton](writeup-skeleton.md), [checked numbers](writeup-numbers.md) and
[figures](results/writeup-figures/README.md).

**Working thesis.** Rewarding shorter correct replies in Halo’s offline GRPO
reduced the tokens Inkling 2 Mini used to follow a changing inventory. The
controlled comparison tests whether the reward ranking drove that saving.
The harder cases show where a shorter answer can cost a correct one.

**Suggested first read.** Open with one inventory decision and the paired
result, including the incomplete held-out check. Explain how the reward works
before showing the shuffle. Close the argument with the supervised comparison
and one wrong answer on a longer list. Keep the effort reconstruction, grader
pilots and release checklist out of the main narrative.

| [Official post-training rubric](https://whitecircle.notion.site/Post-training-426c3dbe9790812fb3bdc4af48a98549) | Points | Where the reader can assess it |
|---|---:|---|
| Measured result on our evaluation and the organizers’ fresh items | 35 | §§2–3 and 7. Three sampling seeds, held-out coverage, reproducible generator. Official fresh results remain unknown. |
| Usefulness | 20 | §§1–2 and 5. A concrete update history, correct answers within a budget, transfer and costs of mistakes. |
| Data and evaluation quality, including what drives the result | 20 | §§3–5. Provenance, overlap, matched reward assignments and supervised comparisons. |
| Writeup quality | 25 | Throughout. Give each figure one question, pair each gain with its strongest limitation and link the underlying records. |

## 1. Open on a decision someone needs to make

**Example to illustrate.** Use the first [development question](results/paired-dev-1/release/items.jsonl),
`dev-bins-0000::depth-1`, sampling seed 0. Step 11 copies Ember’s 26 units into Juniper.
Step 12 moves five units out of Ember. Juniper still has 26. Both models answered 26.
The [release](results/paired-dev-1/release/replies.jsonl) generated 330 tokens and
the [adapter](results/paired-dev-1/adapter/replies.jsonl) generated 226. Label this
an easy illustration. Show the aggregate directly beneath it.

**Author space** — [Describe a concrete workflow, the consequence of a missed update
and the budget constraint. If no application was tried, label it as motivation.]

**Optional demonstration · private replay.** Use the [offline builder](inventory_replay.py)
to walk through the first development question and the deliberately selected
24-step error in §5. The task generator supplies the counts at each step.
Reveal the recorded final answers and generated lengths after predicting the
count. Both examples are synthetic. [If a real workflow was tried, give the
setting, user need, comparison, error cost and evidence separately.]

From the repository root, choose a new output file outside the checkout.
Open it in a browser. The replay makes no model calls.

```bash
python -BS -m competition.state_tracking.inventory_replay --out ../Inkling-replay.html
```

## 2. How many correct answers fit the budget?

Lead with the [paired development run](results/paired-dev-1/README.md).
Use one H200, identical sampling settings, 60 questions × three sampling seeds
and the seed-0 adapter at step 71. Both arms used minimal reasoning effort
(0.1 in the pinned template). Count the matching earlier run only once.

| Measure | Release | Offline GRPO |
|---|---:|---:|
| Mean efficiency credit | 0.4959 | 0.7009 |
| Mean generated tokens | 387.13 | 226.62 |
| Correct / 180 | 177 | 179 |
| Cutoffs | 3 | 0 |

- Lead finding — **41.46% fewer generated tokens**. Paired credit rose by 0.2050
  (95% interval 0.1697 to 0.2363, resampling ten sets with all seeds together).
  Three release cutoffs became correct and one previously correct answer became wrong.
  Avoid claiming an accuracy improvement or equivalence.
- What the saving covers — both arms processed 51,975 prompt tokens across
  180 attempts. Generated tokens fell from 69,684 to 40,791. Including inputs,
  that is **23.75% fewer total tokens** (121,659 → 92,766). The same
  [paired records](results/paired-dev-1/audit.json) support both percentages.
  Input and output tokens can have different costs. Leave dollar savings,
  throughput and deployment latency unquantified.
- [Held-out check](results/heldout-1/README.md) — one seed, 54 common questions.
  Release, sampled-reply SFT and GRPO got 49, 51 and 54 right at 453, 398 and
  250 tokens. Two jobs timed out. Six release and four GRPO replies are missing.
  Five release and three SFT replies hit the cap and count as wrong. The organizers
  will draw their own fresh questions.
- [Figure 1 · Budget](results/writeup-figures/budget.png) — 17 vs 145 correct by
  256 generated tokens on development. These are retrospective counts from 768-token
  runs. Keep wall time descriptive because model order was fixed.

### Could we get the same saving without training?

- [Lower reasoning effort](results/effort-screen-2/readout.json) on the 60 development
  questions at seed 0. At 0.1, 0.05 and 0.02 the release averaged 384, 375 and 368
  generated tokens, with 58, 59 and 60 correct. GRPO at minimal effort averaged 226 with 59
  correct. Against 0.02 it gained 0.173 efficiency credit (95% interval 0.134 to
  0.213) while losing one correct answer. Give the accuracy tradeoff equal billing.
- [One shorter-draft instruction](results/probe-st-2/readout.json) on the hosted
  release, seed 0, 1,536-token cap. The plain and modified prompts averaged 383
  and 398 generated tokens, with 59 and 60 correct out of 60. The added sentence
  cost 20 prompt tokens. The paired credit change was −0.006 (interval −0.040 to
  +0.029). This tests one instruction. Other prompting strategies remain open.

**Analysis note** — The [hosted probe](results/probe-st-2/spread_items.jsonl)
and [local development run](results/paired-dev-1/release/items.jsonl) reuse all
60 item IDs for different problems. Even after dropping all bin names and amounts,
the two sets share no sequence of 12 operation types. Pair only within each comparison.

**Effort check for the methods section** — An offline reconstruction with the
[pinned processor](reward_transfer_worker.py) mapped `minimal` to 0.1. For each of
the 60 local questions, changing that setting to 0.05 or 0.02 changed one input
token. All 240 reconstructed prompt lengths matched the four arms’ recorded counts.
The runs saved lengths, so the token identities come from the reconstruction.
To repeat, render each system and user message pair with the checkpoint’s
`chat_template.jinja`, no tools and the effort from that arm’s `report.json`.
Use Tokenizers 0.23.1 with the checkpoint’s `tokenizer.json` and
`add_special_tokens=False`. Compare positions against the release at `minimal`.

**Author space** — [One sentence on what a fixed budget buys and what the observed loss costs.]

## 3. What did we teach, and what was new?

- Explain why a 12-operation ledger with four bins permits exact verification.
  Use the [sampling probe](results/probe-st-2/) to motivate RL. Across 60 prompts
  with eight samples each, the shortest correct reply averaged 305 tokens and
  the per-prompt median correct reply averaged 364.
  Show how the [generator](generator.py) changes dependencies while holding list length fixed.
  New wording and names, no repeated full program, but short dependency patterns
  recur on 19/60 development and 20/60 held-out questions. Link the
  [overlap audit](results/prompt-overlap/README.md). Keep the organizers’ unseen items separate.
- Trace one training row from [sampling](results/pool-st-1/manifest.json) through
  [group construction](pool.py) to the [Halo recipe](inkling2-mini-offline-grpo-lora.yaml).
  Eight hosted release replies per prompt, 282 fitted groups, 18 separate validation
  groups. Rank-16 LoRA, 71 updates. Give the original sampling provider and model revision.
- Correct normal stops earn `max(0, 1 − generated tokens / 768)`. All other outcomes
  earn zero. Halo uses within-prompt ranks and ties. Only three of 2,256 training
  replies were wrong. A correctness-only reward would leave 280 groups tied.
  A binary pass for correct replies within 768 tokens would leave just 4 groups
  with different rewards. The graded rule keeps all 282. Two correct replies
  took 818 and 978 tokens and earned zero. The [rank audit](results/rank-direction-1/reward-resolution.md)
  counts comparisons on fixed replies. It cannot predict performance after retraining.

**Sampling calculation for the authors.** Join [hosted replies](results/probe-st-2/spread.jsonl)
to [questions](results/probe-st-2/spread_items.jsonl) by item ID. Keep error-free
normal stops whose trimmed answer equals the target. Of 60 questions, 59 had
eight correct samples and one had seven. Average the 60 minima (18,304 / 60)
and the 60 medians (21,820.5 / 60), giving each question equal weight.

**Local provenance rehearsal.** On December 8, sampling 100 rows without replacement
from [staged training data](stage_dataset.py) in file order with Python’s
`random.Random(20261208).sample(train, 100)` gave 800 replies. All matched the
archived responses and reasoning by item and seed. Independent replay of the
operations and reward formula matched every target and reward, including one
wrong answer. This checks local consistency. The organizers draw their own sample.

**Data review space** — [Link the versioned, public training and evaluation data,
split sizes, licenses, generation code and one row traced end to end. Repeat
the provenance check on the published revision.]

## 4. Did reward assignment cause the shorter replies?

[Figure 2 · Reward direction](results/writeup-figures/rewards.png).
Keep the same training prompts, replies, reward values, optimizer and seed.
Assign high rewards to short correct replies, shuffle them among correct replies,
then favor long correct replies. At training seed 2 the means were **222, 393 and
594 tokens** with **59, 59 and 46** correct out of 60. All 14 misses in the long
arm hit the cap. This is [one controlled contrast](results/rank-direction-1/README.md)
with one shuffle. Keep it separate from the seed-0 entry.

**Figure 2 caption notes** — Compare short-first with shuffled first. Both
scored 59/60, with a different miss per arm. Short-first used 43.49% fewer
generated tokens. The reversed arm tests the opposite prediction. The
41.46% headline in §2 uses a different baseline and training seed.

**Mechanism space** — [Explain compression in the model’s written updates.]
The [text audit](results/rank-direction-1/text.md) attributes 76.8% of savings
to numbered step text on 56 parseable shared successes. In the [reconstruction](results/rank-direction-1/text.json),
divide `counts.body_saving` (6,579) by `counts.paired_saving` (8,562).
Internal memory and selective skipping remain unproven. The separate
[direct-answer study](results/silent-rl-1/manifest.json) tested a different
adapter at step 35. It cannot establish how the submitted step-71 adapter
would perform without written reasoning.

## 5. Where does the result carry over, and where does it fail?

[Figure 3 · Transfer](results/writeup-figures/transfer.png). Give each
benchmark a purpose and show accuracy alongside length. Each transfer comparison
below uses one sampling seed. Keep the rosters separate.

| Question | Evidence to include | Qualification |
|---|---|---|
| Do savings extend to other tasks? | [Reasoning Gym](results/gym-transfer-1/) across ten tasks, 471 → 354 tokens, both 95/100. [Code output](results/crux-o-2/readout.json), 389 → 288 tokens, 59 → 60/64. | Three gains and three losses on Gym. No code SFT arm. The cancelled code pilot stays separate. |
| Does the reward contrast transfer? | [Seed-2 Gym comparison](results/reward-transfer-1/paired-audit.md), short-first vs shuffled, 323 vs 470 tokens, 99 vs 97 correct. | Reused questions. 85.2% of savings came from 96 shared successes. |
| Is RL always better than SFT? | [Sampled-reply SFT](results/gym-sft-1/paired-audit.md) got 98/100 vs GRPO 95/100. [Program-written SFT](results/dev-budget-frontier/README.md) got 58/60 vs 48/60 within 256 tokens at seed 0. | GRPO missed the two-answer Gym tolerance. Distinguish the two supervised targets. |
| What happens at twice the length? | [24 updates](results/mit-length-1/README.md), 668 → 351 tokens, 18 → 17 correct. | Failed the no-loss condition. The adapter stopped normally after 345 tokens and answered 15 instead of 12. |
| Did broader abilities decline? | [Easy checks](../role_conflict/results/general-controls-1/) covered instructions, knowledge, arithmetic and tool calls, both 100/100. [Harder math](results/math-guard-1/readout.json), 45 → 46/50. | Ceiling effects. The organizers independently test all four areas. A large regression can disqualify. |

## 6. Open experiments and limits

Use the spaces below only for verified, separately agreed work. If an experiment
does not run, state the gap. Preserve every closed comparison.

| Open question | Evidence needed before adding a result | Space for the outcome |
|---|---|---|
| Does brevity hurt explicit requests for detail? | [DETAIL-1](results/detail-1/design.md) compares 44 requests under the [MIT amendment](results/detail-1/mit-amendment.md). | [Submitted to MIT on Dec 8](results/detail-1/launch.md). Awaiting verified replies and independent grading. |
| How stable is the effect across training seeds? | Matched independent training runs and a common fresh evaluation. The three headline seeds vary sampling only. | **Open.** [Seeds, paired spread, losses, interpretation.] |
| Can a judge reliably detect intermediate mistakes? | Optional appendix only. [Synthetic controls](results/rank-direction-1/snapshot-audit.md) exposed a 384/384 shortcut. Require a stronger blinded comparison and separate false accepts and rejects. | **Offline design only.** [Evidence beyond a simple parser, or omit.] |

### DETAIL-1 working table · fill only after independent grading

| Request type | Release met | GRPO met | What to inspect separately |
|---|---:|---:|---|
| Show intermediate counts | — / 12 | — / 12 | Count accuracy at each requested step |
| Answer three questions | — / 12 | — / 12 | Correct values and missing lines |
| Follow IFEval constraints | — / 20 | — / 20 | Length requirements and other instructions |
| All requests | — / 44 | — / 44 | Format errors, omissions, cutoffs and malformed replies by arm |

Give a verdict only for 44 matched seed-0 pairs with equal prompt lengths
and no request errors. A drop of five or more requests met flags harm.
A drop of two to four is inconclusive. A drop of one, a tie or a gain meets
the screen’s “no loss seen” rule. Report content accuracy
separately from following the requested structure. Report the paired difference,
interval and decision with a link to the grading record. If collection is
incomplete, omit the table and leave explicit requests for detail as an open
limitation. Short-answer controls cannot settle it.

Keep failed [binding](results/wc-binding-1/README.md), [correction](results/wc-correction-1/README.md)
and [omission](results/wc-omit-2/README.md) calibrations separate. White Circle never
supplied the submitted reward or the competition scores.

## 7. How to reproduce and what still needs verification

- [Clean retraining](results/mit-rehearse-1/README.md) reproduced the adapter weights
  and configuration byte for byte in 1,599 seconds with cached assets on one H200.
  Give `bash competition/state_tracking/train.sh OUT` and the pinned image.
- Show [one model-scoring command](../submission.yaml) with a fresh output directory
  per arm. Omit the adapter argument for the release. State the three seeds, minimal
  effort, temperature 0.7 and 768-token cap. Link the full per-seed table in §2.
- **Data and model links.** Give each artifact a pinned, public Hugging Face revision.
  Link the article back from all three cards. The local check used Datasets 5.0.1
  to read each directory without supplying split names. All rows matched their sources.

  | Artifact | Local evidence | Public verification still needed |
  |---|---|---|
  | [Adapter](cards/model.md) | Seed 0, step 71, six inference files | [URL, commit, signed-out file check, article link] |
  | [Training data](cards/dataset.md) | 282 training and 18 validation groups | [URL, commit, split check, article link, 100-row audit] |
  | [Evaluation data](cards/eval.md) | 60 development and 60 held-out questions, including questions with missing replies | [URL, commit, both roster hashes, article link] |

- **Pending public rehearsal** — [Six questions per arm, pinned revisions, exact
  command, runtime and any differences from the archive.] Run only after authorized
  publication. A rehearsal cannot replace the full measurement.
- **Pending manifest agreement** — [Eric to confirm `run.command`, base applicability
  and `run.minutes`.] The prior staged full job took 21,255 seconds. The guide and
  [upstream template](https://github.com/whitecircle/halo/blob/d18283633f241412d888c2d9a3c3858698be38bd/competition/submission.yaml)
  exclude model evaluation and retraining from the 30-minute limit. Use measured timings
  for the exact command named.

## 8. Credits and publication

**Third-party materials** — [List models, datasets, versions, licenses and adaptations.]
Reconcile the [source inventory](writeup-draft.md#third-party-models-and-data) and
`builds_on`. Include the generator, Halo version, hosted sampling route and checkpoint pin.

### Platforms used

[One row per service with purpose, quantity, meter or estimate, and source.]
Reconcile the [platform ledger](results/platform-evidence/README.md) with each
owner. Include Modal, OpenRouter, MIT ORCD, Hugging Face, White Circle, Nebius and
the actual article host. Separate promotional usage from billed amounts. Match
the Modal and OpenRouter partner entries to section 6 of the manifest.

**Private checklist, remove from the article** · Team target December 10 at
5:59 p.m. Eastern. Official cutoff December 13 at 11:59 p.m. Pacific.

- [ ] Rex and Eric write and review the final article. Include the team lead line,
  captions, contradictory evidence and working links. Read the [submission guide](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8)
  and [competition terms](https://whitecircle.com/halo/competition/terms).
- [ ] Confirm publisher, both GitHub App selections and the trajectory requirement.
  Explain any export limitation. Keep raw sessions private. Any approved release
  needs separate redaction and scanning.
- [ ] After authorization, verify signed-out access to model and dataset cards
  naming Halo, the Space or Lovable article, and the X post linking to it.
  Match `finetune.checkpoint`, `finetune.dataset`, `finetune.eval_data`, `writeup`
  and `finetune.post` to the verified links.
- [ ] Synchronize the one-page [submission summary](../SUBMISSION.md) and manifest.
  Verify the matching public branch, final file sizes, history and links. Set
  `final_review` only with explicit approval for the final commit.
