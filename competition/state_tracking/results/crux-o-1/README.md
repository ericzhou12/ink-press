# CRUX-O-1 ended early

**Inconclusive.** All three workers received cancellation signals before their time limits.
Modal did not identify the cause in the available logs. The jobs stopped with 17 of 96
scheduled replies. We saved the original files at `39ef6274` before grading and did not
restart the jobs. Each file covers the beginning of the same fixed list.

| Model | Saved / planned | Right on all saved | Mean generated tokens on the five shared items | Mean tokens including prompt on those five |
|---|---:|---:|---:|---:|
| Release | 6/32 | 6/6 | 212.8 | 332.8 |
| Offline GRPO | 6/32 | 6/6 | 169.0 | 289.0 |
| Supervised | 5/32 | 5/5 | 239.4 | 359.4 |

The [primary comparison](design.md) uses all six questions answered by the release and RL.
Both answered all six correctly. RL generated 1,191 tokens against 1,520 for the release,
a 21.6% saving. It was shorter on each of those six. On the five questions both trained
models answered, RL used 29.4% fewer generated tokens than supervised training.

These small samples cannot establish transfer. The rule required complete coverage, and
cancellation can favor questions that finish quickly. The observed RL credit advantage
over the release was 0.0714. Allowing any credit between zero and one for absent replies
gives a full-roster difference between −0.7991 and +0.8259. The bootstrap intervals in
[readout.json](readout.json) only describe the observed pairs. The identical accuracy of
the saved replies supplies no evidence that the full-roster accuracies are equivalent.

[Manifest and file hashes](manifest.json) · [Selection, rules and local scoring instructions](design.md)
