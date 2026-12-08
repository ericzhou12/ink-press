# White Circle detected the question change but accepted seven stale conclusions

**Decision.** Keep the exact task checkers. The grader missed 7 of 64 stale conclusions in the original synthetic panel, enough to fail its [preregistered criteria](design.md). Do not use it to reward shorter writing, score competition answers, or grade real traces based on this test.

## Results

One current and one stale answer per group, presented in two styles. Within a pair, the proposed answer and the order of the named values are identical. Swapping two revision numbers changes which value is current.

| Measure | Concise | Prose |
| --- | ---: | ---: |
| Correct verdicts | 62/64 | 59/64 |
| Stale answer accepted | 2/32 | 5/32 |
| Current answer rejected | 0/32 | 0/32 |
| Both members of a revision pair correct | 30/32 | 27/32 |
| Correct when newer target entry appeared first | 32/32 | 30/32 |
| Correct when newer target entry appeared last | 30/32 | 29/32 |
| Last target mention baseline | 32/64 | 32/64 |

The verdict changed on 5 of 64 matched renderings. Four favored concise notes and one favored prose. Both styles exceeded the allowed one false acceptance, prose missed the 30-pair minimum, and the discrepancy count exceeded two. There are only 32 underlying groups. Wording, shorthand and length all change together, so this does not isolate a causal effect of token count.

## What the question changes

An independent fixture review identified a shortcut before scoring. A template-aware rule could infer the target slot from the candidate and the agreement of the two middle entries. The [question-only control](context-design.md) covers every concise case where the subjects' latest values differ. For example, if Poetry is now in Birch and Ceramics is now in Aspen, the identical notes concluding “Birch” should be accepted for Poetry and flagged for Ceramics.

The grader got **both sides right on 32 of 32** question changes. A fixed answer-only verdict would fail every pair. This supports sensitivity to context in these specific cases. The original and switched questions were evaluated in separate batches. The 32 new judgments reuse the original examples and are a diagnostic, not an independent replication. In a post hoc split, both concise misses occurred when the two subjects agreed on the latest value. This rules out confusion between their latest values as a sufficient explanation for those misses. It does not identify the underlying cause.

## Evidence and accounting

The policy and main panel were frozen at ca573709. The [first journal](verdicts.jsonl) and the question-only design were committed at f0def7a5 before scoring. The [second journal](context-verdicts.jsonl) and [checksums](raw.sha256) were committed at d3e0c806 before either analysis. Journals contain only a digest, indices and Boolean verdicts. Inputs were synthetic. No model outputs or answer keys were uploaded. These are grader results, not Inkling measurements.

The workspace message count rose from 71 to 199 to 231. Its API reported zero paid usage. Promotional credit fell from $499.8225 to $499.4225, exactly $0.40. The two panels used 160 checked messages and 160 skipped contexts. See [White Circle event context](https://whitecircle.com/docs/latest/events/context) and [usage accounting](https://whitecircle.com/docs/latest/billing/usage).

Reproduce [the main report](scores.json) and [the control](context-scores.json) offline from the repository root.

```sh
d=competition/state_tracking/results/wc-correction-1
(cd "$d" && shasum -a 256 -c raw.sha256)
python -BS -m competition.state_tracking.wc_correction --score "$d/verdicts.jsonl"
python -BS -m competition.state_tracking.wc_question_swap --score "$d/verdicts.jsonl" "$d/context-verdicts.jsonl"
```
