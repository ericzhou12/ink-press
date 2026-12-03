# Release Inkling 2 Mini on original and revised records

The released model answered both questions correctly on all eight fictional records. It supplied the exact value and cited the requested edition even on the four records where the value stayed the same. All four questions about public payroll releases also received the exact value and citation. The release model reaches the maximum score on these fixtures. A matched adapter run can measure whether post-training preserves this ability. Demonstrating improvement requires a separate evaluation with room above baseline.

| Frozen set | Exact value | Correct citation | Both on each question | Both on both questions of a case |
|---|---:|---:|---:|---:|
| Fictional, value changed | 8/8 | 8/8 | 8/8 | 4/4 |
| Fictional, value unchanged | 8/8 | 8/8 | 8/8 | 4/4 |
| Public payroll, value changed | 4/4 | 4/4 | 4/4 | 2/2 |

| Payroll question | Returned value | Returned source |
|---|---:|---|
| January 2024, first estimate | 353,000 | d1 |
| January 2024, first revision | 229,000 | d2 |
| February 2024, first revision | 270,000 | d1 |
| February 2024, first estimate | 275,000 | d2 |

All 20 responses stopped normally and met the two-field JSON format. There were zero missing, malformed or truncated answers. Requests used 3,813 input tokens and 424 generated tokens. The two payroll cases share a release. Simple word overlap already selected all four payroll citations, while it selected both citations on only two of eight fictional records. These counts describe this particular set. [Word-overlap baseline](lexical-baseline.md)

## Verification and compute

The corrected CPU staging job 31520875 completed in 57 minutes 50 seconds on four allocated CPUs. On December 3, 2026, GPU job 31520876 took 1 minute 51 seconds on one MIT H200 using Rex's allocation. The earlier failed attempt consumed three CPU-job seconds and zero GPU time. The run used direct-answer decoding at temperature zero on the frozen public release with no adapter. [Registered design](design.md) · [Earlier attempt](attempts.md) · [Runtime diagnostics](diagnostics.json)

The downloaded original replies had the same SHA-256 on the cluster and after retrieval, `03f500a48adeaabb7f107e7a7356d6c561b3a2644a90634ed5be5de27613cab6`. The predeclared input hash and all 20 item IDs matched in order. The scoring keys stayed local. The original pilot grader and an independent comparison of the saved replies with the keys agreed on all 20 items. [Original replies](raw.jsonl) · [Full scores](scores.json)

To reproduce the scores from the repository root with the registered grader:

```sh
run=competition/role_conflict/results/mit-application-read-1
scratch_dir=$(mktemp -d)
head -n 16 "$run/raw.jsonl" > "$scratch_dir/fictional.jsonl"
tail -n 4 "$run/raw.jsonl" > "$scratch_dir/payroll.jsonl"
python3 -m competition.role_conflict.application_reading.pilot grade --replies "$scratch_dir/fictional.jsonl"
python3 -m competition.role_conflict.application_reading.pilot grade --pilot public-payroll --replies "$scratch_dir/payroll.jsonl"
```
