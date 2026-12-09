# Which updates still appear in shorter replies?

On the 54 shared held-out questions, offline GRPO used 44.7% fewer generated tokens
than the release. Yet it still wrote the expected numbers for **299 of 308 arithmetic
updates that could not affect the requested answer** in the check below. The shorter replies
retain a numerical record of nearly the entire list. Skipping irrelevant steps
would have left many more gaps.

We explored existing seed-zero replies and developed the parser after reading
examples. The check changes no benchmark grade or selection rule. The [held-out runs](../heldout-1/README.md)
had two timeouts, leaving nine complete sets in common. We kept all saved cutoffs in those
sets. The [development run](../dev-eval-1/design.md) has ten complete sets.

## How much of each list is visible?

A hit means that a numbered segment contains every destination count after that operation.
For a move that leaves both bins at 12, the segment must contain 12 twice. The table uses
the first segment bearing each step number. Missing segments count as misses.

| Roster | Model | Mean generated tokens | Hits | Matched alternative hit rate | Replies with all 12 hits |
|---|---|---:|---:|---:|---:|
| Development | Release | 383.7 | 705/720 | 9.3% | 51/60 |
| Development | Supervised | 334.6 | 711/720 | 9.4% | 52/60 |
| Development | GRPO | 225.9 | 713/720 | 7.3% | 55/60 |
| Held out | Release | 452.6 | 554/648 | 9.0% | 38/54 |
| Held out | Supervised | 397.6 | 586/648 | 9.2% | 42/54 |
| Held out | GRPO | 250.2 | 635/648 | 6.8% | 48/54 |

The interpreter computes the destination counts for each step. The matched alternatives
use the same step in the other five questions of that set. Starting counts, operations,
amounts and the queried bin stay fixed. Which bins the operations name can change.
We score the same segment against each alternative, even if the expected counts coincide,
then average within each step. For GRPO the held-out gap is 91.2 percentage points
(95% interval 89.8 to 92.7, resampling whole sets 2,000 times at seed 0).
The 648 steps belong to nine sets, so they provide far fewer than 648 independent observations.

## Do irrelevant arithmetic results still appear?

A swap can repeat both inputs. A copy can quote its source. We therefore exclude every
step where any output equals a touched bin's prior count, the stated amount or the
multiplier for doubling. We also drop alternatives with identical output multisets and
require a different alternative to remain. The interpreter traces the queried count
backward to separate operations that can affect it from the rest.

| GRPO | Steps on the answer path | Steps outside it | Matched alternative rate outside it |
|---|---:|---:|---:|
| Development | 186/186 | 312/314 | 0.78% |
| Held out | 185/187 | 299/308 | 0.31% |

## Where this measure can mislead

The parser recognizes a number at the start of a line or an explicit step label within
a line. It reads until the next label or newline, excluding the label itself. It counts
digit sequences even when attached to a bin abbreviation. Requiring standalone numbers
still gives 285/308 for held-out GRPO outside the answer path.

Some replies repeat the problem before solving it. Allowing any single segment for a
given step raises held-out coverage to 622/648 for the release, 641/648 for supervised
training and 638/648 for GRPO. That changes the ordering. Across both checks,
short replies retain extensive numerical detail. The parser cannot establish which bin
a number belongs to, how the model computed it, or whether writing it was necessary.
It cannot replace a randomized reward control.

## Reproduce locally

From the repository root, the command checks the archived inputs and emits the
[full readout](readout.json) including both sensitivity checks.

```sh
python -m competition.state_tracking.written_updates | cmp - competition/state_tracking/results/written-updates/readout.json
```

## Can a right answer hide a wrong count?

Yes. On development question `dev-bins-0003::depth-4`, the last step swaps Krill
and Fjord. All three GRPO replies gave the correct answer for Indigo, **15**.
All three also recorded **6** for Krill, which held **27**. Two used simple
full-name pairs and one added more text after the pair. These are three draws
on one deliberately selected example. The model never received a second question
about Krill.

This follow-up looks for both bin names **and** their counts after a move or
swap. A swap is especially useful because the correct numbers would still
appear if both assignments were backwards. We used [the same 180 development
attempts per model](../paired-dev-1/), without selecting on final correctness.
The 828 two-bin steps included 42 with identical resulting counts. The other
786 distinguish which bin holds which value. Each step recurs at three sampling
seeds, and many steps share a response. They are not independent trials.

### The choice of reader changes the comparison

Each entry counts steps where the reader recovers both simulator values by name.
The first two rows keep the same steps and vary only the reading rule.

| Reading rule | Steps | Release | GRPO |
|---|---:|---:|---:|
| Simple pair at the end of a numbered line, full names | 724 | 218 | 566 |
| Also allow equations, initials and longer lists anywhere on that line | 724 | 673 | 676 |
| Restrict the second row to steps where both models give two readable assignments | 644 | 643 | 635 |

Both models had a single sequence of lines numbered 1 through 12 for the
724 steps above. Across **all 786** steps, including unreadable layouts, the
first rule recovered 220 and 590 pairs. Allowing initials and joined labels
at line ends gave 288 and 700. The broader rule recovered 677 and 731,
including 224 and 263 of the 291 unequal swaps. A failed extraction can mean
the answer used a different notation. The 644-step subset depends on how both
models wrote. It cannot establish a change in the underlying error rate.

The same caution applies to the [reward experiment](../rank-direction-1/).
Among the 240 eligible steps with a numbered pass in both arms, the broad
reader recovered 228 pairs under shuffled rewards and 220 under short-first
rewards. On the [separate 36-question roster](../seed-stability-1/), the
release and training seeds 0, 2 and 3 gave 28, 94, 101 and 80 simple pairs
of 118. The broader reader gave 114, 115, 118 and 116. Shorter solutions
frequently used a compact pair of assignments. The apparent advantage in
recording state largely vanishes when the reader understands more formats.

### What would the written errors change?

For each discrepancy, start with the simulator state immediately after that
step, substitute just the two written counts and apply the remaining operations
exactly. Reset to the reference state for each check. This tests the consequence
of a local discrepancy, even when the same error appeared on an earlier line.

- Across all 786 steps the broad reader found 11 discrepancies in eight GRPO
  replies on five questions. All changed at least one final bin in this replay.
  Ten left the requested bin unchanged. The one that changed it was step 9 of
  `dev-bins-0001::depth-2`, sampling seed 0. The recorded Lotus count was 22
  instead of 27. Exact continuation gave 22, the actual wrong final answer.
- The narrow full-name rule alone identified eight of those discrepancies in
  six replies, including Lotus.
  The broad reader found one release discrepancy, a reversed swap outside the
  requested count. There were 108 unreadable steps for the release and 44 for
  GRPO. A written count can also be tentative or corrected elsewhere.

This text check cannot measure hidden state, establish that
a written step caused a model answer, or predict how the model would answer
a different query. It changes no grade. A useful next test would fix the
updates and ask separately about each possible final bin.

### Audit the reading rules

We examined notation patterns from the reward experiment before fixing the
[first two readers](../../named_updates.py) in `293a25f3`. We added the broader
reader after seeing the format gap. It extracts literal counts and written
equation results without evaluating the text. For each name it keeps only a
single distinct recognized value. The simulator plays no role in choosing a
value. A [synthetic check](../../test_named_updates.py) recovered all 56
[controlled notes](../binding-probe-1/), including missing assignments. Those
fixtures cannot validate every form of natural writing.

Reproduce the [counts and discrepancy list](named.json) from the checkout root
with the standard library. The two numbers for each discrepancy give the
simulator value first and the extracted value second.

```sh
python -BS -m competition.state_tracking.named_updates | cmp - competition/state_tracking/results/written-updates/named.json
```

## When Inkling wrote `Wait`

The only wrong GRPO answer in the 180 development attempts came from a
question with a particularly simple solution. Lotus starts at 27 and Birch
at 22. Step 2 swaps them. Birch keeps 27 while the list changes Lotus to
78. Step 9 swaps them back. Nothing else changes Lotus, so the answer is
its starting count. A correct final answer alone would say little about
the intervening work.

On **all three draws**, the first count labeled Lotus on the step 9 line
was 22. On draws 1 and 2 the model then wrote `Wait`, recorded 27 on that
line and returned 27. On draw 0 it left 22 and returned 22. These are
three attempts at one question selected after seeing the result.

### How much did the model save on pairs without a checking phrase?

In the [paired comparison](../paired-dev-1/), 119 of 180 pairs had
no explicit checking phrase in either reasoning field. Those pairs accounted
for **17,474 of 28,893 tokens saved (60.5%)**. This groups whole replies.
It cannot measure the cost of checking or say why one reply was shorter.

We chose the phrases after inspecting the Lotus and Krill examples. We
searched for standalone `wait`, `recheck`, `double-check`, `check again`,
`let me check`, `verify` and `hold on`, ignoring case. Only `wait` appeared
in this comparison. Twenty pairs contained it in both replies, 36 only in
the release and five only in GRPO. Nine sets had more such release replies
and one tied. In the 169 pairs with two ordered passes through steps 1 to 12,
19 step positions had a phrase on both sides, of 52 marked positions for the
release and 25 for GRPO.

| Comparison | Paired attempts | Replies with a phrase, first → second | Mentions per 1,000 generated tokens |
|---|---:|---:|---:|
| Release → GRPO | 180 | 56 → 25 | 0.92 → 0.64 |
| Exclude both examples | 174 | 52 → 23 | 0.86 → 0.61 |
| Shuffled → short-first reward, training seed 2 | 60 | 18 → 6 | 1.02 → 0.60 |
| Fresh questions, release → training seed 0 | 36 | 13 → 11 | 1.00 → 1.28 |
| Same fresh questions, release → training seed 2 | 36 | 13 → 10 | 1.00 → 1.30 |
| Same fresh questions, release → training seed 3 | 36 | 13 → 10 | 1.00 → 1.19 |

Among the 177 original pairs where both replies stopped normally, the count
was 54 versus 25. Including question marks and the words `check`, `checking`,
`actually`, `oops`, `correction` and `recalculate` raises the full counts to
100 versus 33. Under that broader rule, the 75 pairs with neither marker
account for just 30.5% of the saving. On the fresh questions the direction
per thousand tokens reverses for all three training seeds under the original
rule. Wording and reply length both matter. These counts cannot tell us how
often the model actually checked its work or whether RL suppressed corrections.

Reproduce [the phrase counts and the selected example](cues.json) locally.

```sh
python -BS -m competition.state_tracking.recheck_cues | cmp - competition/state_tracking/results/written-updates/cues.json
```
