# Which updates still appear in shorter replies?

On the 54 shared held-out questions, offline GRPO used **44.7% fewer generated tokens**
than the release. Yet it still wrote the expected numbers for **299 of 308 arithmetic
updates that could not affect the requested answer** in the check below. This is consistent
with compressing a written record of nearly the entire list. It gives little support to the
idea that the adapter saves tokens by skipping irrelevant steps.

This is an exploratory analysis of existing seed-zero replies. We developed the parser after
reading examples. It changes no benchmark grade or selection rule. The [held-out runs](../heldout-1/README.md)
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
training and 638/648 for GRPO. That changes the ordering. The robust observation is that
short replies retain extensive numerical detail. The parser cannot establish which bin
a number belongs to, how the model computed it, or whether writing it was necessary.
It cannot replace a randomized reward control.

## Reproduce locally

From the repository root, the command checks the archived inputs and emits the
[full readout](readout.json) including both sensitivity checks.

```sh
python -m competition.state_tracking.written_updates | cmp - competition/state_tracking/results/written-updates/readout.json
```
