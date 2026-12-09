# The adapter answered all 40 two-source variants correctly and used fewer tokens on each

The original task asks for one final bin. Here the model has to sum two bins
after twelve updates to five bins. In one version both bins depend on the same
starting count. Changing a single bin name in the question makes the sum depend
on two different starting counts. Each of ten programs has both questions,
each asked under four edits of the starting inventory. A query counts as solved
only when all four replies are right.

| Starting counts needed | Model | Queries solved | Correct replies | Cutoffs | Mean generated tokens |
|---|---|---:|---:|---:|---:|
| One | Release | 8/10 | 38/40 | 2 | 500.55 |
| One | GRPO | 10/10 | 40/40 | 0 | 287.15 |
| Two | Release | 9/10 | 39/40 | 1 | 485.425 |
| Two | GRPO | 10/10 | 40/40 | 0 | 281.50 |

## Why the registered contrast is negative

The gain was one fully solved query with two sources and two with one source.
The [registered difference](design.md) is therefore **(10 − 9) − (10 − 8) = −1**.
The adapter had no misses in either condition. Every normally finished release
reply was also right. One program had a release cutoff in both conditions.
Another had a release cutoff only in the one-source condition. Leaving out
that second program gives zero. The other nine omissions each give −1.

The sign comes entirely from which release replies reached 768 tokens. With
GRPO at ceiling we cannot tell whether the two conditions are equally hard.
Only [three programs match on the arithmetic effects](sensitivity.md).
The results show that the saving extends to a new sum question on these
programs. They cannot identify how the model represents two counts.

## How much of the saving survives without the cutoffs?

Among the 38 shared successes with one source, the adapter used 40.76% fewer
generated tokens. Among the 39 with two sources, it used 41.22% fewer.
Across all 80 pairs, the total fell from 39,439 to 22,746 tokens, a 42.33%
saving. The adapter was shorter on 79 pairs.

A further descriptive check attributes 15,221 of the 16,693 tokens saved
(91.2%) to the 77 pairs both models got right, where the totals were 37,135
and 21,914. Leaving out any one program and keeping all replies on the other
nine yields savings from 40.63% to 43.48%. These are ten overlapping checks
at one sampling seed. The 80 variants do not constitute 80 independent tests.

## Evidence

The [grading files and their receipt](collection.md) were sealed at
`362baf8e`. The [independent readout](independent_recount.json) at
`017a1a51` used the English interpreter frozen at `cf5b1069`. The
[second check](../../test_two_sources_result.py) regenerated the original
programs and matched the entire readout, including the identities of the
queries solved by just one model and every omission. The grading files also
matched a fresh extraction from the private originals. From the repository root run

```sh
python -m pytest -q competition/state_tracking/test_two_sources_result.py
```
