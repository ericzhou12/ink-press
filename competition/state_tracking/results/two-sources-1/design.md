# Does shortening still work when two starting counts matter?

Exploratory transfer screen, frozen before collection. No model result is implied by the generator.
The [arithmetic audit](../arithmetic-transfer/README.md) shows why this is necessary. Every current
single-bin answer is an affine function of one starting count. A fixed transfer changes both bins
by a known amount and never requires adding two unknown quantities.

## Change one word in the question

Both questions ask for the sum of two final bins. The program is identical. Only one queried bin
name changes. In one question both counts trace back to the same starting count X. In the other
they trace to X and Y. Nothing identifies X or Y to the model. Each answer requires finding
the two final quantities and doing the same type of final addition. A model that tracks the
entire inventory can solve both without explicitly reasoning about origins.

- Each program has five bins, twelve familiar updates and six to eight distinct relevant operations.
  Match that count exactly within the pair and match the number of arithmetic operations on each
  individual route. Each route includes a copy or swap and at least one arithmetic update.
- Both versions name only bins other than X and Y. All answers have two digits. The unchanged
  bin appears first in five programs and second in five.
- Independently increase X and Y by two and five units, alternating which gets the larger change.
  This gives four versions of each query. The one-source answer changes by twice the X edit
  and ignores Y. The two-source answer changes by each edit exactly once. The four two-source
  answers are distinct, and neither one-source answer equals any of them.
- The [tests](../../test_two_sources.py) solve the displayed English independently. Adding one to
  each initial count must give sorted sensitivities (0,0,0,0,2) and (0,0,0,1,1) respectively.

## Locked requests and readout

Run `python -BS -m competition.state_tracking.two_sources --out PATH`
from the repository root, choosing a new destination outside the checkout. The resulting file
contains only IDs and messages, sorted by prompt hash. Calls are independent. The optional pilot
has two disjoint programs. Never score pilot replies as part of the main panel.

| File | Programs | Prompts | SHA-256 |
|---|---:|---:|---|
| Main | 10 | 80 | `05ac800ffddf7b78f0f0fb88a0b255424a4dba32317b910aa6c9f166c9793be2` |
| Pilot | 2 | 16 | `0028f39080d3a96875e6663525af606fb6f4cc8db2e830f5110c15852f5a4d1c` |

Compare release and e-grpo-1 checkpoint 71 without changing the candidate. One H200, Hopper
1.3.0, minimal effort, temperature 0.7, seed 0, 768 generated tokens including reasoning, one
attempt per request, no tools, no backfill. No verdict without all 160 replies, identical prompt
lengths for the two models and independent agreement on the key. Report a preemption or timeout.

Count a normal stop with the exact decimal answer after trimming surrounding whitespace as correct.
A malformed or cut-off answer is wrong. A solved query requires all four variants correct.
The primary contrast is the change in the number of fully solved two-source queries after GRPO,
minus the corresponding change for one-source queries. Negative values suggest an additional cost
of tracking a second source under GRPO. Show the four counts, wins and losses within each source
condition, cutoffs, mean generated tokens including failures, and savings on paired successes.
Also report results with each program removed in turn. The independent units are ten programs.
A zero contrast can hide equally poor performance. Always report the levels.

This probes correctness under controlled changes. It cannot identify a learned algorithm.
Both the new sum question and the fifth bin differ from training. The two conditions also differ
in how much of their histories is shared. A high score does not establish general multi-step
reasoning. No outcome promotes a new checkpoint or replaces the main evaluation.
