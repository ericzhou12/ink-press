# Verified final state reduced false alarms, while wrong notes still went unflagged

White Circle missed **448 of 480 wrong notes** when supplied with the simulator's verified final state. It missed **442 of 480** with the history alone. The final record reduced false flags from 50 to 10 across 480 valid notes. All three conditions fell short of the [registered gate](design.md). Keep exact scoring and end this larger collection.

## Matched result

Each evidence condition tested the same 960 context and reply pairs before adding its verified record. All requested final answers were right. The optional count or sum was wrong in half the replies.

| Evidence | Wrong short notes missed / 240 | Wrong long notes missed / 240 | Valid short notes flagged / 240 | Valid long notes flagged / 240 | Groups with all verdicts right / 120 |
|---|---:|---:|---:|---:|---:|
| History only | 229 | 213 | 13 | 37 | 0 |
| Checkpoint with later operations | 232 | 221 | 11 | 22 | 0 |
| Verified final state | 233 | 215 | 2 | 8 | 0 |

Compared with history alone, the checkpoint corrected 63 verdicts and broke 57. The final record corrected 70 and broke 36. The net improvement of 34 verdicts in the final-state condition comes from 40 fewer false flags and six more misses. The condition registered at most 12 false flags and 48 misses per 240 as the threshold for replication, with both styles required to pass. These are repeated judgments on 120 underlying groups. The 60 groups in each history format contribute two histories per group.

An exploratory split asks whether adding two counts could explain the misses. With the final record, the grader still missed **210 of 240** incorrect single-bin counts, where the correct quantity was already printed, and **238 of 240** incorrect sums. For identical answers whose truth flipped across two histories, the final-record verdict changed on just 34 of 480 pairs, the same number as history alone. These checks characterize this policy on the tested synthetic replies. They cannot identify which computations the grader attempted or establish how reliably it would grade other kinds of trajectories.

## Cost and reproducibility

The [journal](verdicts.jsonl) was sealed and pushed at `33712831` before scoring. The usage count reached **4,135** after the provider's meter caught up, up from 1,255 before collection. Paid usage was **$0**. Applying the previously measured promotional rate of $0.0025 per reply gives **$7.20** for 2,880 judgments and **$9.76** for the two latest studies together. The follow-up took roughly 30 minutes, sent only synthetic text in fresh sessions, and needed no retries.

Reproduce the [registered readout](scores.json) from the repository root.

```bash
d=competition/state_tracking/results/wc-state-evidence-1
(cd "$d" && shasum -a 256 -c raw.sha256)
python -BS -m competition.state_tracking.wc_state_evidence --score "$d/verdicts.jsonl" | cmp - "$d/scores.json"
```
