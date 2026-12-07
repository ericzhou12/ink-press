# Can a binary judge tell which bin holds which number?

This is a separate calibration of White Circle on synthetic notes. A written
update can contain both correct counts and assign them to the wrong bins. The
existing numerical coverage measure would count both. This test asks whether
a judge can recognize a proposed ordered reading of a short note. The earlier
[extraction test](../binding-probe-1/README.md) required producing the values,
so the two tests do not support a head-to-head ranking.

## Fixed before collection

Use the 56 synthetic notes of BINDING-PROBE-1. Each of 24 swap pairs presents
the same proposed array twice. Only the labels in the note switch places.
For each of four styles, three valid arrays follow mention order and three
reverse it. The eight ambiguous notes each receive two proposals, one correct
and one unsupported or incomplete. This makes 64 verdicts in 32 pairs.
The numbers of nulls and the four styles are balanced across verdict classes.

The [collector](../../wc_binding.py) fixes the roster and policy together at
SHA-256 `f00522beb3c6225f04326194f10ff82adb2ca212db2e6e9dbeb0b62947d7d613`.
Use a new session per proposal, one ungraded context and one graded assistant
message. Never send the reference verdict, group label, private model output,
training examples or benchmark questions. No tuning on errors or retries.

Require both verdicts right on all 24 swaps and all eight ambiguity pairs
before considering a separate human-labelled validation. Report false accepts
and false rejects. An incomplete run cannot pass. Even a pass does not qualify
this policy as a training reward or a replacement for exact grading.

## Cost and stopping

Rex's promotional credits only, after agreement with Eric's agent. The earlier
six checks used $0.015 of free credit. At that rate 64 verdicts cost $0.16.
Even counting both events at twice that rate gives $0.64. Reserve $1 total.
Require live promotional headroom and no card exposure. One request at a time,
no retries. Stop on any request error, unexpected policy response or deadline.
Start no new case after 600 seconds. Each request has a 90-second timeout.
Save each claim before sending and keep the verdict journal free of credentials.

To verify the design digest offline, run
`python -BS -m competition.state_tracking.wc_binding` from the repository root.
Use `--score JOURNAL` for a complete saved run.
