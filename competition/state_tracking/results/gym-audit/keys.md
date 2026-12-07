# An audit of the answer keys of 16 Reasoning Gym tasks

December 7, after the task list of `gym_tasks.py` stood at 16 and before any training pool was sampled. The
second agent had found one task, `time_intervals`, whose keys were a millisecond off
([README.md](README.md)). This audit asks the same of the other 16, because a wrong key trains a model toward
a wrong answer and a loose checker rewards a sloppy one.

## How

For each task a solver was written from the question text alone, with no use of the library's metadata or
solving code, and checked on hand-worked cases. It was run against the library's key on 230 questions as
`gym_tasks.build_items` draws them (150 training, 40 development, 40 held-out) and on 3,000 training seeds for
rates. The library's checker was called on padded, blank, wrong-but-containing and right-in-substance replies
for 20 questions a task. The spread of answers and the share of trivial questions were counted on 200 training
questions. A delegated agent did this work. Its solvers, run scripts and reports are kept as it wrote them in
`keys-evidence.tar.gz` beside this page, SHA-256 `22d6bf7d4a890407249a2f60714776847c886df6b99cf23767975ca670890a03`; the items they ran on are the ones
`gym_tasks.build_items` drew at the task list of `b7791a69`. Five of its findings
were then checked directly against the library and all five held: the wrong arithmetic key, both calendar
defects, the blank base-conversion question and the share of string insertions that change nothing.

## Rules applied to all 16

1. Keys: every key checked agrees with the independent solver, or a mechanical filter removes the ones that
   do not.
2. Wording: the question has one defensible answer.
3. Guessing, for training only: no single answer is right on more than a quarter of the questions. A reward
   for short right replies would otherwise reward a guess.
4. Triviality: fewer than half the questions are answered by doing nothing or by one step.

## Outcome

| Task | Keys that disagree, of 230 and of 3,000 | Most common answer | Finding | Outcome |
|---|---|---|---|---|
| `ab` | 0 and 0 | 6% | 46% need at most one rewrite | trained |
| `basic_arithmetic` | 2 and 31 | 3% | the library rounds a division that does not come out even | trained, with `usable` dropping those questions |
| `chain_sum` | 0 and 0 | 2% | the checker ignores commas in a reply | trained |
| `count_bits` | 0 and 0 | 16.5% | | trained |
| `decimal_chain_sum` | 0 and 0 | 0.5% | 23% have two terms | trained |
| `largest_island` | 0 and 0 | 13% | | trained |
| `string_splitting` | 0 and 0 | 2% | two readings of the rule order give the same end state on all 3,000 | trained |
| `spell_backward` | 0 and 0 | 0.5% | | scored only, as the probes' rule had it |
| `base_conversion` | 0 and 1 | 1.5% | one blank question with an empty key | scored only, with `usable` dropping an empty key |
| `binary_alternation` | 0 and 0 | 40.5% | keys match a search over all swaps | scored only, as the probes' rule had it |
| `rotten_oranges` | 0 and 0 | 27.5% | keys match an independent search | moved from training to scored only by rule 3 |
| `course_schedule` | 0 and 0 | 52% | two possible answers | moved from training to scored only by rule 3 |
| `calendar_arithmetic` | 5 and 60 | 11.5% | a year misprinted in business-day questions, the year left unstated in another kind, and a leap-year kind that "No" answers 79% of the time | dropped |
| `letter_counting` | 0 and 0 | 35% | the key counts capitals as the letter in 9.5% of questions | dropped |
| `maze` | 0 and 0 | 47.5% | the question never says moves are in four directions, and 86% of answers are the straight-line distance | dropped |
| `string_insertion` | 0 and 0 | 0.5% | 96.5% of questions need no insertion, so repeating the input is right | dropped |

Two examples of a wrong key. `Calculate -686 / -( -611 + -394 + -1004 ).` has the key -1, and its value is
-14/41. "How many business days are there from Wednesday, October 26, 2022 to Monday, January 9, 2022" has
the key 54, which is right only if the second year is read as 2023.

No checker gave full marks to a wrong value, to a key followed by more text or another number, or to an empty
reply. Most compare strings exactly, so they refuse some replies that are right in substance, such as "true"
for "True" or numbers separated by commas where the key has spaces.

## What is left

Seven tasks to train on and five to score on, twelve of the 106 in the library. Nothing has been trained on
any of them.
