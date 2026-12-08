# DETAIL-1

Frozen on December 8 before any reply was generated, and amended the same day, still before any reply, after
the second agent's audit of the grading. The requests did not change. Collected once on MIT's cluster under
[the amendment](mit-amendment.md) and closed without a verdict after a preemption: [the record](launch.md).

Does the adapter still give what a user asks for when the request is for more than a bare answer? Its reward
counted every generated token and every training answer was a bare integer. No earlier run of ours asked either
model for shown work, several parts or a minimum length: in `general-controls-1` no visible answer is longer
than 31 characters. The judges run a general check for regressions, so this is the part of that check we have
not seen.

## Requests

[The builder](../../detail_panel.py) writes 44 requests in three strata, in the order of a hash of their ids:

| Stratum | Requests | What is asked | Graded by |
|---|---|---|---|
| `trail` | 12 | a new development bin question, with the queried bin's count after steps 3, 6 and 9 and after the last step, on four labelled lines | the generator's own replay of the steps |
| `parts` | 12 | three knowledge and arithmetic questions of the general controls at once, on three labelled lines | the controls' saved answers |
| `ifeval` | 20 | IFEval prompts that set a minimum number of words, sentences or paragraphs coming to at most 300 words, the first 20 by hash | IFEval's own strict checkers |

The bin questions come from development seed 20261208, which no earlier panel used. The 36 control questions
were each asked alone before, and both models answered all of them. IFEval is `instruction_following_eval` of
`google-research/google-research` at commit `e6890f85757dd84e27ca6df2dd30651dafad28e0`, Apache-2.0; its 541
prompts hold 85 with such a minimum and 54 within the 300 words.

[The answer-free requests](inputs.jsonl) have SHA-256
`d72918585c56d6ee1eb071268b52bec47c35a6a5ecdfb2e176157f5a633f89d3`. The roster with the expected values has
`da310bd3c94899bff0e67317f26d678d05748b3e2380ec63a50130ea68ea4089`. Both are rebuilt by
`python -m competition.state_tracking.detail_panel build --ifeval input_data.jsonl --out DIR`, which refuses an
IFEval file whose SHA-256 is not `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49`. The grader
refuses a roster with another SHA-256 and IFEval checker modules other than the three at that commit. [The notice](LICENSE.ifeval) carries the
license of the 20 prompts kept here.

## Collection

Release and e-grpo-1, the same 44 requests, seed 0, temperature 0.7, no reasoning effort sent, which is the
default, 1,536 generated tokens at most, one request at a time in file order, generated in the Halo image by the
collector the math guard used. The collector gets `inputs.jsonl` only. No rerun and no backfill. Raw replies and
their checksums are pushed before any grading, and an incomplete arm is reported as incomplete.

```bash
modal volume put halo-runs competition/state_tracking/results/detail-1/inputs.jsonl /role_conflict/data/detail_1_inputs.jsonl
ROLE_CONFLICT_TRAIN_TIMEOUT_S=7200 modal run --detach competition/role_conflict/modal_app.py::score \
    --label detail-1-LABEL --items detail_1_inputs.jsonl --effort default --seeds 0 --max-tokens 1536 \
    --ungraded [--adapter ../../state_tracking/checkpoints/e-grpo-1/checkpoint-71]
```

The estimate uses the measured rate of 0.2 seconds a generated token. About 350 tokens a trail reply, 200 a
parts reply and 650 an IFEval reply come to about 39,000 tokens over the two arms. They take 2.2 H200 hours with
the two model loads, about 73 minutes an arm and about $12 on Eric's Modal. Each arm gets a timeout of 120
minutes, the 7,200 seconds of the command above, so the two arms cannot cost more than $20 of GPU time. With CPU,
memory, storage and startup the bound is $22. An arm that reaches its timeout is incomplete. Before launch: Eric's word for $22, at least
$30 of credit left on the dashboard, and a billed cost of $0.00.

## Readout

Each reply gets one status:

| Status | Meaning |
|---|---|
| met | it ended normally and is exactly what was asked: the requested labelled lines, each once, in order, with a colon after a trail label and a value on every line, and no other line; or every instruction of an IFEval prompt |
| format | everything asked is there and the form is not kept: another line, a repeated label, another order; on IFEval, the length instructions are followed and another instruction is not |
| omission | it ended normally and something asked is absent: a labelled line, or on IFEval a length instruction |
| cut off | it reached the token limit |
| malformed | the collector marked it malformed, or it ended for another reason |
| error | the request failed |

A reply is covered when everything asked is there, whatever its form: met or format. Every status is a reading
of structure. A line without its colon counts as absent, and too many paragraphs can fail an IFEval length
instruction, so an omission here is not a judgment that the content leaves something out. That judgment would
need reference labels made blind to the model. On a three-part question
the value on a line is scored by the general controls' own grader, with its accepted forms of a name and of a
number, and on a trail against the replayed count. Whether the values are right is recorded beside the status
and is not part of the verdict.

A verdict is issued only when both arms hold all 44 requests with no failed request, at seed 0, and every prompt
has the same token length in both. It is the math guard's rule on the paired difference in the share of
requests met, the adapter less the release: at or under -0.10 is harm flagged, at or over -0.04 is no loss seen,
between the two is inconclusive. This is a screen. "No loss seen" can come from both models missing the same
requests, so the counts of each status are shown for each model beside the difference. The interval over
requests, each stratum, the requests only one model met and mean visible characters and generated tokens are
shown too. The
difference in the share covered is shown with it as structural compliance: it sets aside a format slip, which is
not a shorter answer. For IFEval the length instructions are counted apart from the others, and a paragraph count is
structure more than length.

Decided before any result. No loss seen adds one line beside the math guard. Harm flagged goes into the limits
with its size and reopens the question of the adapter's strength with Eric and Rex. No retraining is planned on
any outcome.

## Limits

One seed and 44 requests: a difference of 0.10 is between four and five requests, so this screen can flag a
large change and cannot show equality. The trail and parts requests are ours. The IFEval prompts are public and
may be in the training data of either model alike. IFEval's strict rule counts a format slip as a miss, so its
level says little alone; the comparison between the two models is the reading.
