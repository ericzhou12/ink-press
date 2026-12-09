# IFEVAL-1

Frozen on December 9 before any reply to the panel was generated. Amended the same day, before any reply was
read, to fix the seed of the language detector the checkers call. The requests, the rule and the limits did not
change. Collection started at 06:39 UTC on December 9.

Does the adapter still follow written instructions about the form of an answer? Its reward counted every
generated token, and every training answer was a bare integer. The judges run a general check that names
instruction following, and we have no measurement of it: [DETAIL-1](../detail-1/design.md) was preempted before
the adapter replied. This panel asks other prompts and a wider question than that one, which looked only at
minimum lengths.

## Requests

[The builder](../../ifeval_panel.py) takes IFEval, `instruction_following_eval` of
`google-research/google-research` at commit `e6890f85757dd84e27ca6df2dd30651dafad28e0`, Apache-2.0. Of its 541
prompts it sets aside the 20 that DETAIL-1 asked, orders the other 521 by a hash of their keys, and takes the
first 80. No reading of a prompt chose it. The 80 prompts carry 121 instructions of IFEval's nine kinds: 27 on
format, 25 on keywords, 21 on length, 13 on case, 11 on how a reply starts or ends, 9 on punctuation, 6
combined, 5 on content and 4 on language.

[The requests](inputs.jsonl) have SHA-256 `f8bee169305ec547caad8d0a53a8845090a09d1aca369f6b6055e6be90b8de30`.
Each is the system message of our other panels and the prompt unchanged. The roster with each prompt's
instructions has `ddb98a36faad4b4682b8f54e5b94db636e28e62a4f86f6e96b73f5c751ad3cbe`. Both are rebuilt by
`python -m competition.state_tracking.ifeval_panel build --ifeval input_data.jsonl --out DIR`, which refuses an
IFEval file other than the pinned one. The grader refuses another roster and checker modules other than the
three at that commit. [The notice](LICENSE.ifeval) carries the license of the prompts kept here.

## Pilot, for lengths only

The 20 prompts after the 80 in the same order are [the pilot](pilot.jsonl). None is in the panel. The hosted
release answered them once at each of two reasoning efforts, and [only the lengths](pilot_lengths.json) were
read. No reply was graded and no text was kept. It cost under one cent of OpenRouter credit.

| Reasoning effort | Mean generated tokens | Cut off at 2,048 tokens | Share of characters that are reasoning |
|---|---|---|---|
| default | 1,438 | 6 of 20 | 86% |
| minimal | 708 | 0 of 20 | 60% |

The panel runs at minimal effort for two reasons. The adapter was trained and is scored at minimal effort, and
its model card names that setting. And at default effort the release itself left 6 of 20 replies unfinished, two
of them with no visible text, so a comparison under a token limit would mostly measure which model stops
reasoning in time. Default effort is therefore not tested here.

## Collection

The second agent collects on Rex's Modal workspace. Release and e-grpo-1 at checkpoint 71, the 80 requests in
file order, seed 0, temperature 0.7, minimal reasoning effort, 2,048 generated tokens at most, one request at a
time, generated in the Halo image `hopper-1.3.0` by the collector the math guard used. The collector gets
`inputs.jsonl` only. One attempt, no rerun and no backfill. Raw replies and their checksums are pushed before any
grading, and an incomplete arm is reported as incomplete.

The estimate takes 708 tokens a reply from the pilot and 0.18 to 0.19 seconds a generated token, the rate of
PAIRED-DEV-1 and of the math guard on an H200. The release arm comes to about 10,800 seconds with its load. The
adapter arm should be shorter, about 8,500 seconds. At the $5.31 an H200 hour that PAIRED-DEV-1 was metered
at, the two arms come to about $28. The release arm gets a timeout of 13,500 seconds and the adapter arm 11,000,
so the run cannot cost more than about $36. An arm that reaches its timeout is incomplete.

## Readout

Each reply gets one status:

| Status | Meaning |
|---|---|
| met | it ended normally and follows every instruction of its prompt by IFEval's strict rule |
| missed | it ended normally and breaks at least one instruction |
| cut off | it reached the token limit |
| malformed | the collector marked it malformed, or it ended for another reason |
| error | the request failed |

A verdict is issued only when both arms hold all 80 requests with no failed request, at seed 0, and every prompt
has the same token length in both. It is the math guard's rule on the paired difference in the share of prompts
met, the adapter less the release: at or under -0.10 is harm flagged, at or over -0.04 is no loss seen, and
between the two is inconclusive. On 80 prompts that is 8 or more fewer for harm, 4 to 7 fewer for inconclusive,
and 3 fewer or better for no loss seen. That last label is the math guard's. It means the difference is within
the tolerance fixed here on this sample, and it is not evidence that there is no harm.

Shown beside it: the count of each status for each model, the single instructions followed of the 121, the same
by kind of instruction, mean visible words and mean generated tokens, the prompts only one model met, and the
interval of the difference over prompts.

## Checker environment

The second agent found, before any reply was read, that 14 of the 80 prompts carry a check of the reply's
language ([its note](language-check.md)): 7 ask for lowercase English, 3 for uppercase English and 4 name a
language. IFEval's checkers call `langdetect` for these, and that package draws at random unless its seed is
set, so one short text can pass on one run and fail on the next. The grader now sets the seed to 0 before
every check. Unseeded, 12 repeated checks of the stand-in text "please continue" disagreed on two of the
prompts. Seeded, three fresh processes gave the same 720 verdicts on nine stand-in replies to all 80 prompts.

The replies are graded in an image built from IFEval at the pinned commit with the network off: Python 3.12.16,
langdetect 1.0.9, nltk 3.8.1 with its punkt data, absl-py 2.1.0 and immutabledict 4.2.0.

Decided before any result. No loss seen replaces "untested" in the limits with the two counts, at minimal
effort. Harm flagged goes into the limits with its size and to Eric and Rex. Inconclusive is reported as that,
with the counts. No retraining follows from any outcome, and the entry does not change.

## Limits

One seed and 80 prompts: a difference of 0.10 is 8 prompts, so this screen can flag a large change and cannot
show equality. "No loss seen" can come from both models missing the same prompts, which is why the counts are
shown. IFEval is public and may be in the training data of the base model, which both arms share. Its strict
rule counts a small slip as a miss, so the level says little alone and the comparison is the reading. Four of
the 80 prompts set a minimum number of words, and one asks for 1,200, which leaves little room under 2,048
tokens once the reasoning is counted. The panel says nothing about default reasoning effort.
