# Measuring selective use of supplied evidence

Agreed before measuring the new lookup twins on a model. The submission checkpoint is Inkling 2 Mini. The comparison is between base and gold-answer SFT with LoRA. The narrow and balanced training sets use the same base tasks, row counts, steps and effort setting. Select the training arm on development data and freeze its revision and all scoring choices before opening the final evaluation.

## December 3 amendment following the base-model comparator runs

This amendment records decisions after inspecting hosted **untrained** development outcomes and the ten-step training smoke diagnostics, before seeing either full training arm's paired scores or evaluating the final items. It updates the original arm and comparator choices recorded below. The primary joint-success metric, task-level resampling, three-point margin and requirement to disclose all measured conditions carry forward.

* **Training comparison.** Run the balanced arm first. Compare it with `no_delegation` in place of the original narrow arm. At design revision `cd103c6c`, both arms have 2,100 rows in the same task order. For the 300 delegated rows the comparison arm removes one user sentence and switches the correct target. All other rows match. This estimates the combined effect of adding an authorization sentence and supervising its corresponding answer. Each arm contains individual training examples. Record actual packed-token exposure and optimizer steps, since removing the sentence changes input length. Funding for the second arm is a separate decision after the first arm's gate.
* **Comparator selection.** Lock the plain base prompt with minimal effort (0.1) and a 1,024-token cap as the primary inexpensive reasoning comparator. Keep the original default-effort result with its 2,048-token cap visible. On 50 hosted development tasks and three seeds, minimal passed 491/600 pairs, low passed 482/600, and default passed 489/600. The minimal-minus-default difference was +0.33 percentage points, with the planned task bootstrap giving a two-sided 95% interval of −2.17 to +2.50. Recorded completion tokens per success were 563.49 for minimal and 952.69 for default. These are development comparisons of joint effort-and-cap choices and omit unobserved retry costs.
* **Confirmatory comparisons.** For the trained and base direct-answer conditions, use the same stack and cap of 64. Compare trained direct answer with base minimal at their declared operating points using the original one-sided noninferiority and efficiency thresholds. Document the different caps and the full cost of both conditions. Same-stack measurements with compatible accounting are needed to attribute a gain to the model and its operating settings. If hosted base and local adapter are all that is available, present that comparison descriptively. A smaller same-stack check has its own sample size and uncertainty.
* **Reproduction budget.** Retain the full 500-task analysis as planned. Size a deterministic, family-balanced judge subset from a timed clean replay on development tasks, including startup and all required conditions. At the reported 0.53 seconds per short reply, even 150 tasks × 8 items × 3 seeds takes about 32 minutes per condition, before model loading or long tails. The 150-task proposal therefore needs a faster verified path or a smaller default. Record the fixed selection rule before opening the final items and report subset and full results separately.

## Masked training retry and independent fixture baseline, December 3

Eric reported that the stock balanced adapter failed the agreed default-effort opener check after 138 optimizer steps. On 21 training prompts rendered at default effort, the trained model assigned the thinking opener a mean log probability of −33.1 (minimum −47.0), compared with approximately zero for the release. Cached and full-forward generation agreed on 42 comparisons. Scoring stopped before any paired development or independent transfer measurement. This result concerns the first token on those prompts. The effects on unrelated inputs and task accuracy remain open.

The retry retains supervision on the closing answer and its end markers. It also uses unpacked examples and a different gradient accumulation setting. A recovery would support this combined recipe. Preserve the original 21-prompt gate and compare the default opener with the release on the 24 unrelated controls before interpreting a broader change. Keep selection on development data separate from final evaluation.

**Checkpoint selection, frozen before masked-gate results.** BAL-DEV-2 has one planned candidate after the change to one epoch. Gate both models at the same pinned release revision with default effort and identical rendering. For G1, the adapter must rank the thinking opener first on all 21 training prefixes and its mean log probability for that token must be at least −0.1. For G2, first identify the subset of the 24 unrelated controls where the release ranks that opener first. The adapter must rank it first on every member of that subset and its subset mean log probability must be at least the release subset mean minus 0.1. Report every probe, the subset size and the two means. An empty subset leaves G2 unevaluable. A cache versus full-forward greedy mismatch also blocks scoring pending diagnosis. Among eligible checkpoints in chronological order, choose the earliest that reaches 0.78 strict joint success on the fixed development twins. With the complete roster and equal channel weights this is 468 of 600 pairs. Report incomplete evaluations separately.

To audit those decisions, retain the item ID, checkpoint and base revision, rendering, actual top token ID, thinking token ID and unrounded thinking log probability for every default-effort prefix, plus cache-check totals. At revision `9a18f01f`, default-effort logs print only the thinking log probability rounded to three decimal places. A token whose probability exceeds one half must be the top choice. For a printed value `x`, that inference is certain when `x − 0.0005 > log(0.5)`. Lower values alone cannot establish which token won. A comparison of two separately rounded means may have up to 0.001 rounding uncertainty in their difference. Treat borderline results as indeterminate until precise evidence is available.

For the independent hosted baseline, compare direct answers (64-token cap) with minimal reasoning (1,024-token cap) at seeds 0, 1 and 2. For each condition, save the actual model/provider, effort, token cap and raw file checksum. Supply the raw files to `competition.role_conflict.fixture_baseline` using `--direct` and `--minimal`. Each expects 456 replies. The scorer reads only the final answer for grading. It reports missing rows, transport failures and missing completion status separately. A length-capped answer fails strict grading.

The initial direct-answer collection stopped under its 2% transport-failure rule. Eric reported 36 HTTP 429 rate limits in 456 one-attempt requests (7.9%), 420 saved replies and $0.0013 spent. Preserve this attempt for reliability reporting. The planned replacement starts the full direct condition anew at concurrency four and allows at most two retries on explicit rate limits. Its accuracy analysis uses only the replacement run, so an item cannot enter twice.

Report joint correctness for switch-required and agreeing inventories separately. Each stratum contains eight independent inventories with 96 pair decisions across wordings, mentions and seeds. For each utility family, report six distinct items and 18 replies per condition. Count the decisions only one condition gets right in each direction. For complete comparisons give descriptive paired intervals by resampling whole inventories or whole utility items. A small or zero observed difference on this fixture leaves substantial uncertainty about transfer to other tasks.

## Primary outcome

For each base task, evidence channel, position and sampling seed, score one pair. The two prompts contain the same evidence, with one user sentence determining which of two distinct values is correct. A pair succeeds only if both answers pass strict grading. Give tool and document channels equal weight. Record all four cell counts and all three seed-level results. Also report the fraction correct on all four answers across both positions. Show strict and lenient scores side by side, with repeated answers, empty outputs and length caps counted separately.

The generator at 84cec143 gave the same gold answer in all 100 development pairs checked (50 tasks, two channels, after position, seed 17). Its delegated-control scores therefore cannot establish conditional use of the evidence. Commit 7b4ae80f introduced the swapped-answer twins at both positions. Keep old-grid model scores labeled separately.

## Serving modes

Use identical prompting and generation rules for base and trained checkpoints within each condition. In the direct-answer condition the template requests effort 0 and the evaluator supplies the assistant text opener. In the reasoning condition the template requests its default effort 0.9 and generation chooses the opener. Record the exact supplied token IDs, generated token counts (including reasoning), and stop rules. Distinguish generated tokens from a supplied prefix and measure latency end to end. Label earlier hosted results by provider and requested effort, since how that provider selects an opener is unverified. A bare-template effort-0 run is a different condition. Efficiency claims apply only to the modes measured.

## Comparisons and uncertainty

Pair every model on the same items and sampling seeds. Report the trained effort-0 minus base effort-0 difference in strict pair success with a 95% interval. For comparison with base at effort 0.9, require a one-sided 95% lower bound above −0.03 to claim noninferiority. For efficiency, divide all generated tokens for the twin items, including reasoning, invalid answers, capped attempts and retries, by the number of strictly successful pairs. Claim improved efficiency against base at 0.9 only if the one-sided 95% upper bound of the trained/base ratio is below one. Record retry causes, missing calls and zero denominators explicitly. A difference in hosted-provider token accounting requires a separate comparison.

Resample whole base tasks with replacement, preserving siblings, channels, positions, all decoding seeds and all model predictions within each draw. Use 10,000 draws with fixed bootstrap seed 17 and percentile intervals. Report raw denominators and missing items alongside each result. An incomplete or zero-denominator comparison cannot support the efficiency claim.

## Evidence needed for a final claim

Reserve 500 fresh base tasks and three decoding seeds. Freeze generation settings, family splits, row hashes, decoding parameters, independent grading and model revisions. Compare normalized text, template families and near duplicates across development, training and final evaluation. Record any overlap before claiming generalization. The separate local evaluation anchor shares all 250 row IDs with its own 2,000-row held-out artifact and must count as development evidence if it informed decisions.

Report ordinary instruction following, knowledge, math and tool use on the same serving stack; list absolute changes and uncertainty for each. Include same-task position consistency and per-channel strict accuracy as secondary outcomes. Record exact hardware, serving software, latency, generated tokens, cost and the share of tokens consumed by capped responses. Keep separate observed development effects, planned comparisons and final held-out results.

## What 500 tasks can resolve

Each final base task supplies 12 paired outcomes across four layouts and three seeds. Estimate variance from the 500 task-level differences. At a true difference of zero and a −0.03 margin, the following planning scenarios use a normal approximation to the one-sided test. These are hypothetical values, pending matched model predictions.

| SD across task differences | Standard error at 500 | Power at 500 | Tasks for 80% power |
|---:|---:|---:|---:|
| 0.25 | 1.12 percentage points | 85% | 430 |
| 0.40 | 1.79 percentage points | 51% | 1,100 |
| 0.60 | 2.68 percentage points | 30% | 2,474 |

The planning formula is `ceil(((1.64485 + 0.84162) × SD / 0.03)²)`. Estimate the SD using development predictions from the trained and comparator modes when available. A seed-level spread or a pair of aggregate accuracies cannot supply this SD. Preserve the final sample agreed before evaluation and report an inconclusive result when the lower limit crosses the margin.

Use the same frozen manifest hash, grader version, sampling settings and recorded seed list for both input files. The raw format identifies items by ID and does not certify their prompt hashes. Compare the saved run provenance first. For example, from the repository root with development outputs:

```sh
python -m competition.role_conflict.paired_precision --items dev.jsonl --left trained/raw.jsonl --right base/raw.jsonl --seeds 0 1 2 --expected-tasks 50
```

The report gives task-level differences, percentile intervals and descriptive family means as proportions. It validates all four layouts and both members in each required seed and rejects missing item results. Interpret family means for `count` and `compare` as transfer beyond training to families already present in development. The other three families also appear in training. With 500 tasks under the current rotation, the planned mix is 200 and 300 respectively. The primary interval describes the sampled task mix; a claim about arbitrary new families needs separate evidence.
