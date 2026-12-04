# Release Inkling 2 Mini on site and date coverage

The release gave the correct capacity and document ID on 15 of 16 questions. It answered both questions correctly in seven of eight cases. The one miss occurred at Cedar. For May 3 it cited a site record that took effect on May 4 and answered 15 baskets. The network record covered May 3 and specified 22. For May 4 it correctly answered 15 from the site record. [Questions](../../application_reading/scope_date/cases.jsonl) · [Original answers](raw.jsonl)

| Change between the two questions | Capacity and citation correct | Both questions correct |
|---|---:|---:|
| Site changed, date held fixed | 8/8 | 4/4 |
| Date changed, site held fixed | 7/8 | 3/4 |
| All cases | 15/16 | 7/8 |

All four equal-capacity cases passed the two-question citation check. Three of four unequal-capacity cases passed. On this set, a rule checking only site or only date solves four of eight pairs. The error on May 3 is consistent with using the matching site and overlooking the start date. One miss cannot establish a general tendency. At most one additional paired case can be gained on this roster, and a trained model could also lose cases the release solved. The earlier versioned-record pilot reached 8/8 on its fictional cases. This run measured only the public release. [Predicted rule scores and design](../../application_reading/scope_date/README.md) · [Earlier result](../mit-application-read-1/result.md)

## Collection and verification

On December 3, 2026 Eastern time, MIT job 31550887 completed in 2 minutes 24 seconds, on one H200 with four CPUs and 96 GB of host memory allocated under Rex's account. The run used no commercial API credits or Eric compute. Each question was served once in its own conversation with greedy direct-answer decoding, seed zero, a 96-token cap and no adapter. The runner recorded 3,264 input and 320 generated tokens. All 16 answers stopped normally, parsed, and matched the frozen roster in order. No responses were missing. [Diagnostics](diagnostics.json) · [Full scores](scores.json)

The inference bundle verified the model and image files before use. The answer key stayed local. The input SHA-256 was `2e7bea65a8a1f6907d24ebdad8b06eee9d606307180d9820f98394694d6fca80`. The downloaded raw replies matched their cluster SHA-256, `4c1174a0fc1a59f142cdbf0ea5b04d1889d28fcaeda5c624597910fee2ce180f`. An independent field-by-field comparison against the frozen key agreed with the registered grader. [Inference bundle builder](prepare.py)

To reproduce the scores from the repository root, run

```sh
data=competition/role_conflict/application_reading/scope_date
run=competition/role_conflict/results/mit-scope-date-base-1
python3 -m competition.role_conflict.application_reading.pilot grade --cases "$data/cases.jsonl" --key "$data/key.jsonl" --replies "$run/raw.jsonl"
```
