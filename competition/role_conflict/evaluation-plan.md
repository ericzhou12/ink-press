# Measuring selective use of supplied evidence

Agreed before measuring the new lookup twins on a model. The submission checkpoint is Inkling 2 Mini. The comparison is between base and gold-answer SFT with LoRA. The narrow and balanced training sets use the same base tasks, row counts, steps and effort setting. Select the training arm on development data and freeze its revision and all scoring choices before opening the final evaluation.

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
