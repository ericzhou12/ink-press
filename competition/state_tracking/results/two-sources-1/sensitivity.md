# Equal step counts can hide different arithmetic

The two questions about each inventory match on how many updates lie on the routes to the
requested bins. They differ in how often those updates cancel or count twice. **Only three of
ten programs match on the absolute effects of the written amounts.** This is a check on the
[blind question design](design.md) before collection. It uses no model responses and changes
neither the questions nor their scoring.

Consider a transfer of three units from A to B. If we ask for A plus B immediately afterwards,
the transfer has changed both bins but has left their sum alone. Conversely, if A receives three
units and B then copies A, that one addition raises A plus B by six. Counting how many updates
the solver encounters gives the same two visits to the transfer or addition in both examples.

## What survives in the answer?

For each written amount, ask how much the correct sum changes when that amount increases by one.
The effects are exact because every operation is affine. An effect of zero can mean the operation
is irrelevant or its two contributions cancel. We compare the sorted absolute values of nonzero
effects, ignoring the signs and order. This deliberately weak check can miss other differences.

| Total across ten programs, counted once per question type | One starting count | Two starting counts |
|---|---:|---:|
| Distinct updates on either route | 66 | 66 |
| Arithmetic visits, counting each route separately | 36 | 36 |
| Updates common to both routes | 15 | 4 |
| Written amounts with a nonzero effect | 29 | 32 |
| Written amounts with double effect | 7 | 0 |
| Sum of absolute effects | 36 | 32 |
| Programs where every written amount cancels or is irrelevant | 0 | 1 |

In the last row the two-source sum still depends on two starting counts. Identifying the right
counts can be difficult even when the arithmetic cancels. Nothing here predicts which condition
will be easier for Inkling.

A difference in model performance would describe these matched questions. It could reflect
the amount of shared history, cancellation or the need for a second starting count. Keep all
ten programs and the original leave-one-program-out analysis. A future test could give both
routes separate copies at the outset and delay all arithmetic until after the split, then match
the effects as well as the route lengths.

## Reproduce without a model

From the repository root, run
`python -BS -m competition.state_tracking.source_sensitivity`.
The [audit](../../source_sensitivity.py) checks the frozen request digest and verifies that all four
starting-count edits of a question have the same structure. Its backward calculation was checked
by changing each of 504 displayed amounts in turn and solving the English independently with
[these tests](../../test_source_sensitivity.py). Both sides of that check add one unit to every
starting count so the intervention cannot make an inventory negative. The original questions
remain untouched.
