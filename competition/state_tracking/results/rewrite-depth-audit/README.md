# Which A::B programs can isolate the number of rewrite rounds?

The short design breaks down when we control what the model sees at the start.
For eight symbols, 1,632 disjoint pairs match on input composition, rewrite count
and answer length. **Zero** also match on how many swaps and deletions are ready
in the first round. A model could distinguish the groups by looking only at
adjacent symbols before it has tracked a single change.

## How we counted

We enumerated all 344,064 programs of lengths 7 through 9 under the four
[Reasoning Gym 0.1.25 rules](../gym-probe-1/design.md). Each round applies
all eligible neighbor pairs simultaneously. They cannot overlap. We count
one swap or deletion as one rewrite. Every program below takes at least four
rewrites and ends with a nonempty answer.

| Symbols | Rounds compared | Matching requirements | Disjoint pairs | With different answers |
| --- | --- | --- | ---: | ---: |
| 7 | ≤2 vs ≥4 | Same symbol counts, rewrite count and answer length | 248 | 104 |
| 7 | ≤2 vs ≥4 | Also same initial swap and deletion counts | 0 | 0 |
| 8 | ≤2 vs ≥4 | Same symbol counts, rewrite count and answer length | 1,632 | 920 |
| 8 | ≤2 vs ≥4 | Also same initial swap and deletion counts | 0 | 0 |
| 9 | 3 vs ≥5 | All preceding controls plus initial inversions | 328 | 260 |
| 9 | 3 vs ≥5 | Also same peak number of pending symbols in the linear solver | 128 | 96 |

At length nine we also require at least three answer symbols and two distinct
symbol types in the answer. An inversion is a right-facing symbol anywhere
before a left-facing one. The last column requires different answers inside
each pair. It permits an answer to occur again in a different pair.

Within a matched group with side sizes a and b, at most min(a, b) pairs
are possible. If the most common answer appears m times across both sides,
at most a + b − m pairs can have different answers. The smaller bound is
attainable because each answer can pair with every other answer class.

## What the model could do instead

A left-to-right solver keeps unmatched right-facing symbols separately for A
and B. Each incoming left-facing symbol cancels the latest pending symbol of
the same letter if one exists. Otherwise it survives. The surviving left-facing
symbols come first, then the remaining right-facing ones, each in input order.
This linear scan and the parallel simulator agreed on all 344,064 inputs and
on the 12 answers from the two completed probes.

We can test whether GRPO changes accuracy as the parallel procedure takes
more rounds. A result alone cannot tell us which algorithm the model uses.
These counts precede overlap checks and sampling. They neither define a test
roster nor measure model performance. There are no model calls in this audit.

Run `python -BS -m competition.state_tracking.rewrite_depth` from the repository
root. For lengths seven and eight, `stricter` adds initial moves to `base`.
For length nine, `stricter` adds peak pending symbols to the inversion match.
