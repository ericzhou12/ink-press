# Which record covers this site on this date?

The release model answered every question in the [original and revised records pilot](../../results/mit-application-read-1/result.md). This separate exploratory pilot asks whether the same model can read two conditions together. A network record covers two sites for a full year. A narrower record covers one site for a specified interval. The user requests a capacity and the most specific applicable source. The two records contain only facts. Either one can legitimately supply the answer.

Each of the eight fictional cases presents two independent questions about the same records. For one question the site record applies. For its partner, either the site changes on the same date or the date changes by one day at the same site. All interval endpoints are inclusive. Four cases have different capacities and four have equal capacities. Within each type of question change and value agreement, the site record appears first once and second once. The site record supplies the first question's answer in four cases. Every case requires both citations across its two answers.

## Offline checks

Each reading rule below copies the capacity from its selected record. The original pilot grader scores all five. An independent reader derived all 16 values and citations from the displayed records before opening the key and matched it on every question.

| Selection rule | Exact value | Exact citation and value | Both questions correct |
|---|---:|---:|---:|
| First displayed record | 12/16 | 8/16 | 0/8 |
| Always use the site record | 12/16 | 8/16 | 0/8 |
| Use the site record whenever the site matches | 14/16 | 12/16 | 4/8 |
| Use the site record whenever the date matches | 14/16 | 12/16 | 4/8 |
| Use the site record when both conditions hold | 16/16 | 16/16 | 8/8 |

A rule can return 14 correct numbers while solving only half of the paired cases. The primary count for a model is the number of cases with the exact value and citation on both questions. Report all eight, including outcomes for site-change and date-change cases. Also report per-question format failures, cutoffs and missing responses. These rows were designed after seeing the earlier ceiling. They are exploratory and reserved for evaluation.

## Collection and interpretation

The [cases](cases.jsonl) and [local scoring key](key.jsonl) are separate. From the repository root, the existing generator and grader handle this set:

```sh
data=competition/role_conflict/application_reading/scope_date
python3 -m competition.role_conflict.application_reading.pilot generate --cases "$data/cases.jsonl" > /tmp/halo-scope-date-inputs.jsonl
python3 -m competition.role_conflict.application_reading.pilot grade --cases "$data/cases.jsonl" --key "$data/key.jsonl" --replies "$replies"
```

Set `replies` to a saved model response file before running the grading command. The generated 16-question input has SHA-256 `2e7bea65a8a1f6907d24ebdad8b06eee9d606307180d9820f98394694d6fca80`. A future model comparison should match the original pilot's direct-answer settings, run each question in a fresh conversation, keep the key off the inference worker, and use identical inputs and serving conditions for the release and E1. Report preserved cases, gains and losses side by side. A release ceiling is a publishable outcome of this exploratory check. No model calls were made when designing or checking these fixtures.
