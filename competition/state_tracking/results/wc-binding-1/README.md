# White Circle accepted 13 of 24 wrong-bin swaps

On December 7, White Circle correctly judged 45 of 64 synthetic proposals. It
accepted 17 of the 32 incorrect proposals and rejected two of the 32 correct
ones. It failed the [advance rule](design.md) set at `785121e4`. We will keep
this policy out of training and automated evaluation of Inkling’s written work.

For example, the note `J=23, L=33` asked for jasmine followed by lilac. The
judge accepted `[33, 23]`. An unordered check also finds both numbers present.
The two checks share a failure mode that matters for interpreting our counts
of written updates.

| Note format | Pairs with both verdicts correct | Incorrect proposals accepted | Correct proposals rejected |
|---|---:|---:|---:|
| Initials | 1/6 | 5/6 | 0/6 |
| Spaced names | 6/6 | 0/6 | 0/6 |
| Joined names | 3/6 | 3/6 | 0/6 |
| Equations | 1/6 | 5/6 | 0/6 |
| One missing bin | 3/4 | 0/4 | 1/4 |
| Unlabelled numbers | 0/4 | 4/4 | 1/4 |

Only 11 of 24 swap pairs and 3 of 8 ambiguity pairs passed both checks.
Among swaps, the judge accepted every correct proposal. This makes an
overall accuracy number alone misleading. The six spaced-name pairs are
too few to justify trusting that format in real traces. This test concerns
one binary policy on synthetic notes. It does not measure Inkling accuracy
or compare directly with the earlier extraction task.

## Evidence and cost

The US Events API returned 64 completed target verdicts in 64 fresh sessions.
Each session had one skipped context and one graded proposal. No retries or
private model traces. The [journal](verdicts.jsonl) was pushed at `91d20585`
before computing the [report](report.json). Its SHA-256 is
`5db1e8332fc1c0154a1bd68084fa2ace9e995aad60a93e3cdeb35e752c5315a2`.

Rex’s promo balance went from $499.9825 to $499.8225, a $0.1600 decrease.
The workspace usage API went from 0 to 64 message checks for the day and
reported zero paid cost. No credits were added.

Reproduce the verdict counts without contacting the provider from the repository root.

```bash
d=competition/state_tracking/results/wc-binding-1
python -BS -m competition.state_tracking.wc_binding --score "$d/verdicts.jsonl" | cmp - "$d/report.json"
```
