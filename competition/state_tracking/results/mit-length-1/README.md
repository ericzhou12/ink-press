# The adapter stayed shorter on longer lists and lost one correct answer

**The pilot missed its registered accuracy condition.** On 18 new development
questions with 24 operations each, the release answered 18 correctly and the
unchanged offline GRPO adapter answered 17. The adapter generated fewer tokens
on all 18 questions. The [design](design.md) required no net accuracy loss
as well as savings overall and when both models were correct.

| Measure | Release | GRPO checkpoint 71 |
|---|---:|---:|
| Correct | 18/18 | 17/18 |
| Total generated tokens | 12,032 | 6,323 |
| Mean generated tokens | 668.44 | 351.28 |
| Mean when both correct (17 pairs) | 662.06 | 351.65 |
| Cutoffs or malformed turns | 0 | 0 |
| Mean credit at 1,536 tokens | 0.56481 | 0.72823 |

Generated tokens fell 47.45% overall and 46.89% on the 17 shared successes.
Mean credit rose by 0.16341. One correct answer became wrong and none changed
in the other direction. On `ml1-dev-bins-24x4-0002::depth-8` the adapter stopped
normally after 345 tokens and returned 15 for an expected 12. Each of the other
depths (2, 4, 12, 16 and 20) had three correct answers per model. See the
[full breakdown](readout.json).

These three sets and one sampling seed give little precision on accuracy.
The length and the generation allowance both doubled from the 12-operation
benchmark. These are familiar templates with fresh programs. One miss cannot
establish a systematic length limit, and this run cannot establish accuracy
preservation or transfer to unrelated tasks.

## Evidence

One H200 on MIT Engaging ran the release and then the adapter in separate
processes. [Job 32076633](raw/accounting.json) finished normally in 42 minutes
43 seconds on December 7. [Both arms](raw/progress.txt) completed without
request failures. The raw replies and remote checksums were pushed in
`06a5ff7c` before scoring. The [worker](infer.sh) and [input hashes](bundle.sha256)
were fixed at `b1c46f0f`.

Verify from the repository root.

```bash
D=competition/state_tracking/results/mit-length-1
(cd "$D/raw" && sha256sum -c finished.sha256)
python -m competition.state_tracking.mit_length "$D/raw/release.jsonl" "$D/raw/adapter.jsonl" | cmp - "$D/readout.json"
```
