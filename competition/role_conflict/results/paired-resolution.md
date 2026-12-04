# Reading ties and sparse changes on the record tests

The [MIT release baseline](mit-application-read-1/result.md) answered both questions on each of eight fictional records. If a matched adapter later ties on all eight, the observed result will be eight preserved successes. An adapter that loses one case would score seven of eight, a change of 12.5 percentage points. The two payroll cases share a release and are reported separately.

The [sealed reading protocol](../transfer-commitment.md) has 32 records per stratum. One record therefore moves a cell by 3.125 percentage points. The independent unit is the whole record, including both source questions. Rewording a question or repeating its seed does not add another independent record.

## What the existing scorer returns

The table uses constructed outcomes for one complete 32-record cell at seed zero. A gain means only the candidate answered both questions correctly. A loss means only the release did so. All other records in these examples are joint successes. Each row passed through the existing paired comparison, with 10,000 whole-record resamples and random seed 17.

| Candidate gains | Candidate losses | Candidate minus release (points) | Registered bootstrap interval (points) | Exact two-sided sign-test p, illustrative |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | [0, 0] | No discordances |
| 3 | 0 | +9.375 | [0, 21.875] | 0.2500 |
| 6 | 0 | +18.750 | [6.250, 34.375] | 0.03125 |
| 7 | 1 | +18.750 | [3.125, 34.375] | 0.07031 |
| 3 | 3 | 0 | [−15.625, 15.625] | 1.0000 |

Two comparisons can have the same net gain and different numbers of regressions. Report the gain and loss counts next to the absolute scores. A zero difference can also represent three gains and three losses. When all records tie, every bootstrap draw contains only ties, yielding a point interval even if the sample consists entirely of joint failures.

For scale, suppose records were independent random draws with the same probability of a disagreement. With zero disagreements in n records, the exact one-sided 95% upper limit on that probability is `1 − 0.05^(1/n)`, about 31.2% for eight or 8.9% for 32. These deliberately authored records do not establish either limit for real users. The sign-test examples condition on the number of discordant records and assume that independent disagreements are equally likely in either direction under the null. They illustrate sensitivity to sparse counts. The original endpoints, bootstrap and checkpoint selection rule still govern the study.

Verification used only constructed records and the committed [comparison](../fixture_baseline.py) and [bootstrap](../paired_precision.py). For each row, assign the first listed number of records candidate-only success, the next listed number release-only success, and joint success to the remainder. For the sign calculation, double the smaller inclusive binomial tail under probability one half and cap at one. No sealed input, answer key or new model output was needed.
