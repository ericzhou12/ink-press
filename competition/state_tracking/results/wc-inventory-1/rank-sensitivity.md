# One veto can reverse the training signal for two replies

The [inventory pilot](design.md) asks whether a process grader catches
wrong notes. What would a mistaken flag cost if we used it in training?
We replayed the reward calculation on the submitted training groups,
without calling a judge or updating any weights.

Of 2,256 replies, 2,253 gave the correct final answer. Two correct replies
took 818 and 978 tokens, beyond the 768-token reward budget. That leaves
2,251 positive **rewards**. Only 1,116 of these got strictly positive
**advantages** after comparison with the other seven replies to the same
question. The distinction matters because GRPO uses relative scores.

For each of the 2,251 replies in turn we changed just that reply's reward,
computed normal scores from the eight midranks, and restored the original
group. A veto sets the reward to zero. The other scenarios subtract the
credit for 1, 8 or 32 tokens, keeping at least one token of credit above
zero. These are hypothetical interventions on the same data. No tokens
were generated or removed.

| Intervention | Any rank changes, of 2,251 | Flagged advantage goes from positive to negative, of 1,116 | Other advantages going from negative to positive, total |
| --- | ---: | ---: | ---: |
| Veto | 1,979 | 1,116 | 1,028 |
| 32 tokens | 1,708 | 721 | 649 |
| 8 tokens | 937 | 189 | 172 |
| 1 token | 288 | 2 | 0 |

The hard veto forces a reply to the bottom. The less obvious cost is
that a different reply can move above the group midpoint without any new
evidence in its favor. For example, the fifth-ranked reply in a group of
eight distinct positive rewards moves to fourth when the best is vetoed.
Ties can change this effect. Changes to or from exactly zero advantage do
not count as sign reversals. The same reply can move in multiple scenarios.

**Practical implication.** Keep the exact check for this entry. A weaker
penalty limits the effect of a false flag but can also do nothing when a
flag is justified. An eight-token penalty left all ranks unchanged in
1,314 of 2,251 interventions. Judge accuracy alone would miss that tradeoff.

These are counts of possible interventions on 282 groups, not error
frequencies, independent samples, gradient measurements or a performance
prediction. Correct final answers can still have wrong notes. We have
no labels for all those notes. No real replies were sent to White Circle.

[Code](../../wc_rank_sensitivity.py) · [Full counts](rank-sensitivity.json)

Reproduce from the private repository root with the standard library.

```bash
python -BS -m competition.state_tracking.wc_rank_sensitivity |
  cmp - competition/state_tracking/results/wc-inventory-1/rank-sensitivity.json
```
