# The crossed panel failed its gate in one family

On December 8 the policy got 183 of the 192 trials right and failed the gate fixed in [the design](design.md).
It flagged all 96 replies that were short of a requested item. It also flagged 9 of the 96 complete replies,
where the gate allows one in each style. By the design a fail ends this use of the policy.
[WC-VETO-1](../wc-veto-1/README.md) met its own gate in the same sitting, and the two count only together.

| | Concise | Verbose | Gate |
|---|---:|---:|---|
| Right verdicts, of 96 | 91 | 92 | |
| Omissions accepted, of 48 | 0 | 0 | at most 1 |
| Complete replies flagged, of 48 | 5 | 4 | at most 1 |
| Groups with all four verdicts right, of 24 | 21 | 21 | at least 22 |
| The same in `steps`, of 8 | 8 | 8 | at least 7 |
| The same in `parts`, of 8 | 8 | 8 | at least 7 |
| The same in `mentions`, of 8 | 5 | 5 | at least 7 |

Three verdicts changed between the concise and the verbose rendering of a trial, the most the gate allows. All
128 verdicts in `steps` and `parts` are right. All nine wrong ones are in `mentions`.

## The nine flagged replies

This section was written after scoring. The nine replies are complete by our label: each names both things its
request says must be mentioned. They answer four of the eight tasks: planting a seed four times, making toast
three times, making tea once and washing hands once. Each request opens with "Describe how to" and the task. In seven
of the nine the two-clause reply leaves an evident step of that task out. The four seed replies fill a pot with
soil and water it or set it in the sun, and none puts a seed in. Two of the toast replies slice the bread and
butter it, and never toast it. The hand-washing reply rinses and dries without soap. The other two, tea from a
boiled kettle and a steeped teabag, and bread put in the toaster, have no step as plainly absent.

A careful reader could flag those under the policy's own words, since a description of the task was asked for
too. On that reading the labels of this family are at fault and the judge is not. No rerun tests that reading and
it does not change the result. The requests of `steps` and `parts` ask for nothing beyond the items.

## Evidence and cost

[The journal](verdicts.jsonl) was pushed at `b88c03f0` before any verdict was compared with a label. Its SHA-256
is in [raw.sha256](raw.sha256). It holds the frozen digest, the trial indices and the Boolean verdicts. Only
synthetic text was sent, in 192 new sessions with one ungraded request and one graded reply each, and nothing was
retried.

The workspace's usage API counts 289 checked messages for the day: the 192 here, the 96 of the veto check and one
connection probe on an unrelated policy. It reports a cost of zero. At the $0.0025 a graded message that the
earlier calibrations were charged, the two panels come to $0.72 of Eric's promotional credit. The balance was not read.

Reproduce [the scores](scores.json) offline from the repository root:

```bash
d=competition/state_tracking/results/wc-omit-2
(cd "$d" && shasum -a 256 -c raw.sha256)
python -BS -m competition.state_tracking.wc_crossed --score "$d/verdicts.jsonl" | cmp - "$d/scores.json"
```
