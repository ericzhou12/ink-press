# SFT answered all four questions where the release hit its token limit

On the 100 primary questions, GRPO used 15.5% fewer generated tokens than
supervised fine-tuning (SFT) but answered 95 correctly to SFT's 98. The
[design](design.md) allowed at most two fewer correct. The comparison failed
that requirement. The paired mean difference was −64.96 tokens per question
with a 95% bootstrap interval of −104.98 to −23.75.

SFT alone was right on four questions and GRPO alone on one. All five
losing replies ended normally. On each of the four SFT wins, GRPO wrote a
shorter, wrong reply. On the 94 questions both answered correctly, GRPO
used 74.53 fewer tokens on average.

Excluding binary alternation and string splitting leaves 77 correct for GRPO
and 78 for SFT on 80 questions. The mean difference falls to −32.08 tokens
and the interval spans zero (−70.41 to 17.44). On the 20 separate controls,
GRPO got 20 right and SFT got 18, with two SFT cutoffs.

## Which questions changed hands?

This exploratory table joins the [release and GRPO comparison](../gym-transfer-1/paired-audit.md)
to the [supervised comparison](readout.json) by question ID. Each row gives
total generated tokens, including mistakes and cutoffs. The same GRPO
replies appear in both comparisons.

| Models answering correctly | Questions | Release tokens | SFT tokens | GRPO tokens |
| --- | ---: | ---: | ---: | ---: |
| All three | 91 | 38,661 | 35,868 | 29,642 |
| Release and SFT | 3 | 1,578 | 1,454 | 1,019 |
| Release and GRPO | 1 | 327 | 237 | 434 |
| SFT and GRPO | 3 | 4,608 | 3,001 | 2,221 |
| SFT alone | 1 | 1,536 | 1,158 | 574 |
| None | 1 | 398 | 204 | 1,536 |
| Total | 100 | 47,108 | 41,922 | 35,426 |

The release hit the 1,536-token limit on all three questions that both
trained models recovered and on the one that only SFT recovered. SFT also
kept all three release successes that GRPO lost. The single GRPO cutoff
was on the question all three missed. This sample gives no reason to
credit cutoff recovery uniquely to RL. The 91 shared successes depend on
the observed answers and cannot establish how either model would perform
at a different token limit.

## Recount

The private [raw archive](raw/finished.sha256) at `00f2560c` preceded the
[SFT grades](grades_sft.jsonl) at `210fdfb8`. The independent recount used
the exported grades and reply metadata without reading solutions. All 12
task rows and the three aggregate rows agreed, including the intervals.
The command below checks the registered primary comparison from the
repository root.

```sh
d=competition/state_tracking/results/gym-sft-1
python -BS -m competition.state_tracking.gym_paired_recount sft "$d/raw" "$d/grades_sft.jsonl"
```

For the three-model table, join each arm's `grades_*.jsonl` to its
`raw/<arm>/replies.jsonl` on `item_id` at seed zero. Use the release and
GRPO files from `gym-transfer-1` and SFT from `gym-sft-1`. Exclude
`course_schedule` and `rotten_oranges`. Group by the three `right` flags,
sum `completion_tokens` within each group and count cutoffs by
`finish_reason == "length"`.
