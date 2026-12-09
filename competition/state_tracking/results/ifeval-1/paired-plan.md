# Could fewer cutoffs hide a loss in instruction following?

This secondary check was specified during collection on December 9, before reading
model replies or grades. The [original screen](design.md) still decides the verdict
on all 80 prompts. The [Gym comparison](../gym-transfer-1/paired-audit.md) motivates
the question. Both models got 95 of 100 right there, but three gains from avoided
cutoffs offset three normally finished mistakes.

## Count the changes in both directions

For each prompt that only one model passed, classify the failed reply as a cutoff,
a malformed reply or a normal answer that missed an instruction. Within each class
show prompts gained and lost by GRPO. The three net changes must sum to its overall
change in prompts passed. A gain from avoiding cutoffs can coexist with a loss among
normal answers. Keep both figures even when they cancel.

## Compare the same prompts

The original visible-word means use each model's own normally finished replies.
Different cutoffs can change which prompts enter the means. On the subset where
both replies finished normally, count visible words by whitespace and total
generated tokens separately. Show each total and the numbers shorter, tied and
longer. Among pairs using fewer tokens after GRPO, count how many kept at least
as many visible words. This avoids inferring the length of the final answer from
the total cost of generating it.

This subset depends on both outcomes. The analysis cannot recover what a truncated
reply would have said or measure factual quality, level of detail or internal reasoning.
The panel uses minimal reasoning effort. It does not settle the separate question
about requests for detail in the [interrupted study](../detail-1/design.md).

## Reproduce after independent grading

Run `python -BS -m competition.state_tracking.ifeval_pairs READOUT_JSON` on the
independent grader's full report. The [audit](../../ifeval_pairs.py) checks the
pinned input, the [grading copies](collection.md) against their receipt, and
the reported counts, means, paired interval and decision. It uses the grader's
lists of prompts met by just one model. It cannot verify the language or format
judgments themselves. It emits aggregate counts only. With an incomplete panel,
do not run this analysis.
