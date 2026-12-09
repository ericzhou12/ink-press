# Can a process check catch an incorrect note when the answer is right?

This is a prospective test on synthetic text. It has no bearing on which
adapter we submit. In a [development example](../written-updates/same-instruction.md)
three trained models recorded the same wrong count for an unasked bin but
gave the right final answer. That example motivated the error type. None of
those replies, histories or labels go to the service.

## One decision

Would a White Circle veto help an efficiency reward choose a correct set
of notes over an incorrect one? The task's exact final-answer check stays
in place. All candidates here pass it. An answer-only check therefore
accepts every candidate, including half with a wrong note. A simulator
that checks each named count can recover every label on these templates.
We test whether the more general text grader can approach that standard.

For each of 64 pairs of histories, change one digit of an early operation
and leave the rest fixed. Every candidate is right in exactly one of the
two histories. For example, start Beryl at 47, transfer 5 out, change only
other bins, then subtract 4 from Beryl. A note saying 38 is correct. If the
transfer was 7, the same note is wrong. The requested bin is unchanged.

Cross signed changes and transfers, increasing and decreasing earlier and
final changes, two or eight intervening operations, presence of a remark
that the count is irrelevant, and order of the initial bins. Each history
gets both possible counts in short and long prose. Grade each separately
with two policies, one asking for accurate counts and one spelling out
ledger replay. The question and response are identical between policies.
The test varies wording together with length. It does not isolate token
count. The policies differ in name and instructions.

## Readout fixed before collection

The primary comparison counts **fully correct groups** for each policy.
A group needs eight correct verdicts across two histories, two candidate
counts and two styles. Report how many groups only one policy gets
entirely right in each direction. There are 64 groups, not 1,024
independent observations. Report false flags and misses by style.

For each history, consider two separate contests. Veto a flagged candidate,
prefer the short one among survivors and abstain if neither survives.
When the short one is wrong, choosing long rescues a mistake. When the
short one is right, choosing long introduces one. Count both and show
abstentions separately. An always-accept policy makes no rescues and an
always-reject policy abstains on all contests.

A policy warrants independent replication only if it gets at least 32 of
64 groups entirely right, falsely flags at most 6 of 128 correct replies
in each style, rescues at least 64 of 128 errors and introduces at most
6 of 128. These are screening thresholds, roughly a 5% false-flag ceiling
and at least half the errors rescued. They cannot authorize a new reward,
a claim of training improvement or a change to the submitted checkpoint.

## Collection and budget

Rebuild the [pilot](../../wc_inventory.py) with
`python -BS -m competition.state_tracking.wc_inventory`. The digest of the
cases, policies and screening thresholds is
`2f5e332924c1016ef9e2e17f88fb13fb64dff2243c38bbd7f52824920f9a7a31`.

Use the [bounded collector](../../wc_pilot.py) only with the owner's
promotional quota and confirmed team allocation. One new session per
verdict, one skipped context and one graded message. Stop on any error,
unexpected billing, overlap or timeout. No retries. At most 2,048 events,
90 minutes and an estimated $2.56 in promotional usage at the observed
rate. Seal a complete Boolean journal before scoring with `--score PATH`.
Never score a partial run.

If the screen fails, stop. If it passes, register new histories and a
precision target separately before any replication. Keep the pilot out of
the confirmation estimate. The combined ceiling for this work and the
[revision study](../wc-reward-stress-1/design.md) is $200 of promotional
credit. This pilot cannot launch a larger collection.
