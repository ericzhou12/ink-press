# WC-OMIT-2

Frozen on December 8 before any live call. No verdict exists yet.

Does one White Circle policy notice that a reply leaves out an item the user explicitly asked for, when neither
the reply nor the request gives the answer away alone? [WC-OMIT-1](../wc-omit-1/design.md) asked the same
question and was never run, because [a rule that read only the reply](../wc-omit-1/shortcut-audit.md) labelled
all of its trials right. This is a test of the judge on synthetic text. It measures nothing about Inkling.

## Trials

[The module](../../wc_crossed.py) takes the first panel's 24 requests about three items, in three families of
eight: the amount after each of three changes, three lettered questions, and a description that must mention
three things. A list of exactly four entries is left out, since a count needs no judge.

In each group two requests ask for two of the three items each, and two replies show two items each:

| | reply shows the first pair | reply shows the second pair |
|---|---|---|
| request asks for the first pair | complete | one requested item absent |
| request asks for the second pair | one requested item absent | complete |

Each reply is written concisely and verbosely, which gives 8 trials a group and 192 in all. Which two pairs a
group uses moves over the three choices. Every distinct reply is complete once and short of an item once, and
every distinct request gets two complete replies and two short ones. A rule that reads the reply alone, the
request alone, the style, the family or a length therefore gets exactly half the trials right, and
[the tests](../../test_wc_crossed.py) check each, the first panel's shortcut among them. A reply that is short
of an item also shows one the request did not ask for, and the policy says such an item does not matter.

A judge can still pass by matching words of the request against the reply. On this text the task is no more than
that, so a pass admits only a check on real replies.

The SHA-256 over the policy, the gate and the shuffled trials is
`ff5b8cdfa13a8b28b4312e033da9a3481efa7fcb8e19a637b4c4a766558c01a6`. Print it with
`python -BS -m competition.state_tracking.wc_crossed`.

## Collection

As in the first panel: each trial is a new session, the request goes first and is not graded, then the reply is
graded by the one inline policy. Only this synthetic text leaves the machine. The collector stops at the first
malformed response, failed request or after 20 minutes, with no retry, and a partial journal is not scored. The
journal of trial indices and Boolean verdicts is pushed before it is scored.

It runs on Eric's White Circle workspace: 192 graded messages and 192 ungraded ones, 384 requests at most. At
the $0.0025 a graded message the earlier calibrations paid, the expected cost is $0.48 of promotional credit.

## Gate

Fixed in the digest:

- per style, at most one omission accepted and at most one complete reply flagged, of 48 each;
- per style, all four verdicts right in at least 22 of the 24 groups, and in at least 7 of the 8 groups of each
  family;
- at most three changes of verdict between the concise and the verbose rendering of one trial, over the 96 such
  pairs.

Added after [the second agent's audit](crossover-audit.md), with the panel and its gate unchanged: a judge that
flags any item not asked for also gets every trial here right, so a pass counts only together with a pass of
[WC-VETO-1](../wc-veto-1/design.md). The two then admit one further step, a comparison with reference labels on
real replies that are made blind to the model and are about omission alone. A fail of either ends this use of the
policy. Neither result changes the exact scoring of the submission or adds a reward.

## Status

Not run. Eric's workspace has an environment. The key in `.env` was refused by the API as invalid on December 8.
