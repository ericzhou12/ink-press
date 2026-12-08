# Two checks on the interpretation of shorter answers

Exploratory checks specified while the GPU job was queued. They do not change the [registered test](design.md), its 100 primary questions, or the separate 20 controls. Run only after the raw archive has passed the [blind checks](../../reward_transfer_audit.py), been pushed, and received independent grades.

**Could stopping early on mistakes create apparent savings?** Compare total generated tokens with the total obtained by charging every mistake the full 1,536-token allowance in both arms. A wrong answer after 10 tokens and a cutoff after 1,536 contribute equally to this second total. This keeps every question in the comparison without discounting an early mistake. It is the complement of capped efficiency credit at 1,536, scaled back to token units. It is neither measured compute nor an estimate of the cost to repair a mistake.

**Could the result depend on two tasks?** The registered interval resamples questions. Questions from the same generator can share failure modes, as discussed in [Adding Error Bars to Evals, section 2.2](https://arxiv.org/pdf/2411.00640#page=4). In the earlier [release comparison](../transfer-economics/README.md), omitting one task at a time concealed how concentrated the net gain at 768 was. Here, omit every pair of the ten primary tasks in turn. Report the full range across the 45 remaining panels of 80 questions, including how many reverse sign or tie. These overlapping panels are sensitivity checks, not 45 independent replications or a new confidence interval. Keep the originally named eight-task comparison visible regardless of outcome.

All differences subtract permuted from ordinary. Negative token totals favor short-first training. Positive correct counts favor it. The count by 768 uses the original completed decodes. It does not model what a model told about a shorter limit would do.

From the repository root, pass the sealed raw folder and the two independent grade exports in this order.

```sh
python -BS -m competition.state_tracking.reward_transfer_audit "$RAW"
python -BS -m competition.state_tracking.reward_transfer_sensitivity "$RAW" "$ORDINARY_GRADES" "$PERMUTED_GRADES"
```
