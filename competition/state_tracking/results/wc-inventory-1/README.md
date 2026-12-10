# Neither policy reliably caught an incorrect optional count

White Circle graded all 1,024 synthetic replies in the [registered
inventory audit](design.md). Both policies failed the replication screen.
All requested final answers were correct. Half the optional counts were
wrong.

| Measure | Direct policy | Replay policy |
|---|---:|---:|
| Fully correct groups, out of 64 | 3 | 0 |
| Wrong short notes missed, out of 128 | 93 | 93 |
| Wrong long notes missed, out of 128 | 100 | 99 |
| Correct short notes falsely flagged, out of 128 | 27 | 25 |
| Correct long notes falsely flagged, out of 128 | 10 | 14 |
| Wrong short reply displaced by the right long reply, out of 128 | 31 | 29 |
| Right short reply displaced by the wrong long reply, out of 128 | 19 | 20 |

The other wrong-short outcomes were 93 wrong choices for each policy and
four and six abstentions. When the short reply was right, the corresponding
abstentions were eight and five. Three groups passed only the direct
policy. The two policies were tested on the same examples and the 1,024
verdicts share 64 underlying groups.

Telling the judge to replay the ledger gave similar results. A false flag
can take credit away from a correct, concise reply. Even on these simple
histories, the resulting ranking was unreliable. We stopped this approach
at the preset gate and kept exact correctness for training and evaluation.

This measures retrieval and checking together. It leaves open whether the
judge would work with an authoritative state record supplied by a simulator.
That requires a new comparison using unseen histories. The operation that
changed the label in this pilot was at the start of the log, so this result
says little about a grader's ability to replay a longer history.

## Evidence and cost

The [sealed journal](verdicts.jsonl) was pushed at c9f414d1 before scoring.
It holds the fixture digest, trial indices and Boolean verdicts.
The live workspace count rose from 231 to 1,255 graded messages, with zero
paid usage. At the observed promotional rate of $0.0025 per judgment, this
used an estimated $2.56 of Rex's promotional grant. The run used synthetic
text, separate sessions and no retries.

Reproduce the readout from the repository root.

```bash
p=competition/state_tracking/results/wc-inventory-1
(cd "$p" && shasum -a 256 -c raw.sha256)
python -BS -m competition.state_tracking.wc_inventory --score "$p/verdicts.jsonl" | cmp - "$p/scores.json"
```
