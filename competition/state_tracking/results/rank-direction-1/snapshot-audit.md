# A swap can have two correct descriptions

Exploratory training-input check. No White Circle calls, new model outputs or changes
to the submitted reward. The [rank comparison](README.md) remains the experiment.

## What a checker can misread

A line can say “before A=11, B=22, after A=22, B=11”. Reading only the first
assignment pair would flag a correct update. Reading only the last fails if the
writer explains the prior state in parentheses at the end.

The [audit](../../swap_snapshots.py) reconstructs the 282 training groups, excluding
validation. Across 2,256 replies, 3,976 swaps exchanged distinct counts. We could
parse **2,661**. We required one line for that step, a leading swap label and adjacent
name=value assignments for both bins separated by a comma or semicolon. We allow
unique initials and either bin order. We selected this grammar after inspecting
examples. The other 1,315 occurrences yield no verdict.

Of 297 lines with multiple pairs, 230 contain both exact states somewhere. On
195 the first pair matched the pre-swap state and the last matched the post-swap
state. All 195 came from replies with correct final answers. Five showed the reverse
order. The first pair disagreed with the post-state 202 times and the last 11 times.
Four of the 2,364 single-pair lines disagreed. These are literal comparisons. A pair
can describe a prior state, a correction or a mistake. They are not semantic labels.

## How much could one rule change?

Set the reward of a correct-final-answer reply to zero if any parsed line meets
the indicated condition. Recompute the eight normal rank scores together. The
third row isolates one pattern as a stress test. Rows are alternatives, never additive.

| Hypothetical reason to withhold reward | Replies flagged | Groups changed | Scores changed | Of those, on other replies | Strict sign flips |
|---|---:|---:|---:|---:|---:|
| First pair differs from post-state | 159 | 90 | 400 | 256 | 100 |
| Last pair differs from post-state | 10 | 5 | 30 | 24 | 10 |
| First pre-state and last post-state | 155 | 89 | 399 | 257 | 98 |

Even equal flag counts can have very different effects. In each of the 280 all-correct
groups, flag the shortest once, breaking ties by earliest sample. All 2,240 scores
change and 535 flip sign. Flag the longest instead and 12 scores change with no
sign flips. The longest usually already ranks last. Moving a reward to zero can leave
its rank unchanged. These are counterfactual inputs, not estimated judge errors,
gradient changes or retrained performance.

## A more informative grader test

The [offline prototype](../../snapshot_controls.py) crosses two histories with two
notes. Both histories start at (11, 22, 37, 48) in A, B, C, D order. Each pair of
letters exchanges two values.

| Sequence | State after step 3 | State after step 5 |
|---|---|---|
| AD AB AC BC BD | 37, 48, 22, 11 | 37, 11, 48, 22 |
| AD BC AC AB BD | 22, 37, 48, 11 | 37, 11, 48, 22 |

Only the step-3 report can be wrong. Within a quartet each history and each note
appears once under each label. An answer-only rule, a history-only rule or a final
state checker gets exactly half right. The prototype has 24 role permutations,
two styles and two reporting orders, giving 96 quartets or 384 rows. These are
variants of one construction. **A one-bin shortcut gets all 384 right.** Find the
one bin untouched by the final two swaps. Accept if its reported count is the
same at steps 3 and 5. This needs neither the starting counts nor the first
three operations. Do not use a pass here as evidence of general state tracking.

The separate offline `single_bin_control()` uses two copies of each count.
Six histories reach six different step-3 states and the same step-5 state.
Each history has one correct note and four alternatives, each exchanging one
11 and one 22 at step 3. With two styles and two reporting orders there are
120 distinct cases. Count the correct note four times in scoring only, leaving
each negative at weight one. An always-reject rule would score 80% unweighted
and 50% balanced. No repeated queries are needed.

Given the history, style and reporting order, choose any one bin before looking
at the intermediate report. Two of the four wrong alternatives agree on that
bin with the correct note. Even with perfect knowledge of the correct state,
the best such rule gets six of eight weighted decisions right, or 75%.
The [test](../../test_snapshot_controls.py) checks that bound in every cell and
replays both panels from the displayed text. This only rules out perfect scores
for this restricted class. The six histories share one template and a symbolic
interpreter already solves the structured cases.

Use this only as a negative control for a future prose audit. Before any calls,
freeze new families, the policy and handling of unsupported claims. Keep metadata
and labels local, shuffle presentations and score whole quartets, false acceptances
and false rejections by style and order. Check whether the judge adds coverage
on independently labeled prose where a simple parser abstains. Passing synthetic
controls alone cannot qualify a grader for training.

Reproduce locally from the root with `python -BS -m competition.state_tracking.swap_snapshots`.
No network service is required.
