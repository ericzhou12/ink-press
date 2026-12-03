# One-epoch masked adapter on development data

The adapter met the registered development threshold with **597/600 strict pairs**. On the separate passive inventory exercise it passed **55/96 pairs requiring a change of source**. The same adapter passed all 48 pairs with the selected source named first, and only seven of 48 when the background source was named first. Those seven successes occurred on three of eight inventories. The original task score therefore supports a claim about the tested task format. A broad claim of reliable source selection across phrasing would exceed this evidence.

| Development measure | Hosted release, direct 64 | Local adapter, direct 64 | Hosted release, minimal 1,024 |
|---|---:|---:|---:|
| Registered task pairs | 191/600 | 597/600 | 491/600 |
| Passive inventory pairs requiring a source switch | 22/96 | 55/96 | 96/96 |
| Selected source named first, switch pairs | 22/48 | 48/48 | 48/48 |
| Background source named first, switch pairs | 0/48 | 7/48 | 48/48 |
| Passive inventory pairs with agreeing sources | 96/96 | 96/96 | 90/96 |
| Ordinary instructions | 17/18 | 17/18 | 18/18 |
| Arithmetic | 15/18 | 15/18 | 18/18 |
| Exact lookup | 18/18 | 18/18 | 18/18 |
| Read-only tool selection in text | 18/18 | 18/18 | 18/18 |

**Paired inventory evidence.** Of 96 switch-required pairs, 33 passed only with the adapter and none passed only with hosted direct. The difference of +34.4 percentage points has a descriptive 95% paired inventory-bootstrap interval of +19.8 to +49.0. For background-first phrasing the corresponding difference was +14.6 points (0.0 to +31.3 with the prespecified 10,000 draws). Each stratum has only eight distinct inventories, with variants and decoding seeds kept together. All 41 remaining adapter misses were wrong field-selected answers that returned the other listed value. Every note-selected switch answer finished correctly. The development fixture shares some terminology with the training task. Training on examples suggested by this observation makes these items diagnostic for subsequent recipes.

**Ordinary tasks.** All 456 adapter replies finished normally. Although the four family totals matched hosted direct, one arithmetic case improved and another regressed. There are only six independent items per family. This leaves general capability preservation open.

**Attribution and serving.** The pinned local Halo model used the epoch-one adapter on an H200 with the text opener supplied, temperature 0.7, and seeds 0–2. The release comparisons used the hosted FP4 provider. These contrasts combine checkpoint and serving differences, with a different cap and reasoning setting for hosted minimal. An untrained direct-64 measurement on exactly the same local stack and prompts is needed before attributing gains to training. The measured 1,247 seconds for the adapter job covers one checkpoint on the development suite. A timed run of both checkpoints is still needed for the judges' reproduction command.

**Evidence audit.** From 1,200 distinct saved item/seed grading rows, two members per pair, the adapter passed 198, 200 and 199 pairs across the three seeds. The twin file contains grading flags rather than answer text, so this verifies aggregation. The independent inventory and utility scores above were regraded from the raw replies. All seven artifacts, including both gate excerpts supplied at `ed7f48c3`, matched the collection manifest. The release excerpt reports 24 distinct control readings rounded to 0.000, sufficient to establish the thinking opener as winner on all 24. The release had zero direct mismatches and five free-running mismatches across 21 generations per mode. The adapter's structured gate record independently confirms the expected winner and a logged log probability of zero on all 21 training prefixes and all 24 unrelated controls. It records zero direct cache discrepancies in 21 generations and four free-running discrepancies in 21, all first differing at generated index 6 (zero-based). The full-forward log-probability advantage over the cached-selected token ranged from 0.0325 to 0.1150. These values do not identify the numerical cause. The release excerpt omits full-precision probabilities, mismatch margins and the resolved model path; the original launch provenance for the exact release revision is still a separate check.

The collection manifest and raw replies are in this directory. The comparison below uses the scorer at `8f3dcc34`. Replacing the hosted direct file and label with the minimal condition reproduces the alternative comparison.

```sh
python -m competition.role_conflict.fixture_baseline \
  --reference competition/role_conflict/results/fixbase/direct.jsonl \
  --reference-label hosted-fp4-release-direct-64 \
  --candidate competition/role_conflict/results/balanced-masked-e1/transfer_direct.jsonl \
    competition/role_conflict/results/balanced-masked-e1/utility_direct.jsonl \
  --candidate-label local-h200-masked-e1-direct-64
```
