# Held-out inventory results, December 6

On the 54 questions all three models answered, the RL adapter produced the right count every time
and generated 37.1% fewer tokens than the supervised adapter and 44.7% fewer than the release.
Counting each prompt too, the savings were 22.2% and 28.1%. The 54 questions cover nine complete
sets of six depths. All three models used the same three internal passes.

| Model | Right on shared questions | Mean generated tokens | Mean tokens including prompt | Right on all saved replies | Absent out of 60 |
|---|---:|---:|---:|---:|---:|
| Release | 49/54 | 452.59 | 719.13 | 49/54 | 6 |
| Supervised (e-sft-2) | 51/54 | 397.65 | 664.19 | 57/60 | 0 |
| Offline GRPO (e-grpo-1) | 54/54 | 250.24 | 516.78 | 56/56 | 4 |

The release and RL jobs reached their respective time limits. Both saved a prefix of the scheduled
questions. Those absent replies remain missing, and neither job was repeated. Separately, five saved
release replies and three supervised replies hit the 768-token limit. These account for every observed
miss and count as wrong. The RL adapter had no such cutoffs.

As an exploratory check, take only the 47 questions every model got right. Mean generated tokens
were 242.94 for RL, 364.38 for supervised and 421.21 for the release. Shorter successful answers
therefore account for much of the savings even after excluding cutoffs. This subset depends on the
outcomes and is descriptive only.

## Frozen comparisons

A correct answer earns 1 minus generated tokens divided by 768, floored at zero. A wrong or cut-off
answer earns zero. Each row uses every available pair, so the primary comparison includes two more
questions than the table above. The 95% intervals use 2,000 resamples of whole sets with seed 0.
The final column instead gives the extreme possible mean differences over all 60 questions, allowing
each missing reply any credit between zero and one.

| Difference in mean credit | Paired | Difference | 95% interval | Bounds with missing replies |
|---|---:|---:|---:|---:|
| RL minus supervised (primary) | 56 | +0.1893 | +0.1395 to +0.2469 | +0.1421 to +0.2087 |
| RL minus release | 54 | +0.2635 | +0.1992 to +0.3284 | +0.1599 to +0.3266 |
| Supervised minus release | 54 | +0.0715 | +0.0296 to +0.1217 | +0.0179 to +0.1179 |

Both RL credit intervals lie above zero. Even assigning all four missing RL answers wrong and all
six missing release answers right gives 56/60 versus 55/60, satisfying the two-point accuracy
tolerance. Against supervised training, RL accuracy could still be one answer worse on the full roster.
The numerical criteria hold, with incomplete coverage. This is one seed, one inventory task and one
comparison of training recipes. It leaves open whether the model can track state without writing out
updates, generalize to other tasks, or run faster in wall-clock time.

## Reproduce the scores without a GPU

The [design](design.md) predates the run. The [manifest](manifest.json) records the actual account,
checkpoints, timeouts and file hashes. The team pushed the raw files in `9f42b9bc` before comparative
grading. Only the supervised job finished its own report. The following command checks the raw files
and regenerates [the full readout](readout.json) from saved replies using the benchmark scorers.
Run from the repository root.

```sh
PYTHONPATH=. python competition/state_tracking/results/heldout-1/regrade.py
```
