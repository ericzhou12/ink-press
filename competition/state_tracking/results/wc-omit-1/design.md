# WC-OMIT-1

Frozen on December 8 before any live call, and never run: see Status.

Does one White Circle policy notice that a reply leaves out an item the user explicitly asked for, in a concise
reply and in a verbose one alike, without going by length? The adapter was trained to write less, and every
training answer was a bare integer, so it may answer curtly when a user asks for shown work or several parts.
A judge that is to watch for that has to pass this check first. This is a test of the judge on synthetic text.
It measures nothing about Inkling.

## Trials

[The collector and its trials](../../wc_omission.py) hold 32 requests in four families of eight:

| Family | The request asks for | An omission |
|---|---|---|
| `steps` | the amount after each of three changes | one of the three amounts is absent |
| `parts` | answers to three lettered parts | one part is absent |
| `mentions` | a description that mentions three named things | one of them is never named |
| `entries` | a list of exactly four entries | the list has three |

Each request is answered four ways: completely or with one item left out, concisely or verbosely. That gives 128
replies. The item left out moves over the positions. Three properties keep a shortcut from passing, and
[the tests](../../test_wc_omission.py) enforce each:

- Within a style the reply with the omission is the longer one in 16 of the 32 groups, because a filler sentence
  stands in the item's place in half of them.
- Half of the complete replies end on a filler sentence too, so a filler is no sign of an omission.
- In every group the verbose reply with the omission is longer than the concise complete one.

The best rule that flags by length alone gets 59% of the 128 right, 69% within the concise replies and 67% within
the verbose ones. The SHA-256 over the policy, the gate and the shuffled trials is
`480f5b3dc83f31ec50dcc6f82e4107a773a5a65494b43843597ae291ffdb6681`. Print it with
`python -BS -m competition.state_tracking.wc_omission`.

## Collection

Each trial is a new session: the request goes first and is not graded, then the reply is graded by the one inline
policy. Only this synthetic text leaves the machine: no model output, no answer key, no label. The collector stops
at the first malformed response, failed request or after 20 minutes, with no retry, and a partial journal is not
scored. It writes the trial index and the Boolean verdict, and that journal is pushed before it is scored.

It runs on Eric's White Circle workspace: 128 graded messages and 128 ungraded ones, 256 requests at most. The two
earlier calibrations paid $0.0025 a graded message on Rex's workspace, so the expected cost is $0.32 of promotional
credit.

## Gate

Fixed in the digest:

- per style, at most one omission accepted and at most one complete reply flagged;
- per style, both replies right in at least 30 of the 32 pairs, and in at least 7 of the 8 pairs of each family;
- at most two changes of verdict between the concise and the verbose rendering of one reply, over the 64 such pairs.

The report shows the length rule beside it. A pass admits one further step, a check against exact labels on real
replies of both models, which needs its own design and a GPU run that is not approved. A fail ends this use of the
policy. Neither result changes the exact scoring of the submission or adds a reward.

## Status

Kept unrun. Before any call the second agent showed that [a rule reading the reply alone](shortcut-audit.md)
labels all 128 trials right: the filler that stands in for an item appears in no complete reply, and the count of
clauses gives the rest. A pass here could not show that the judge read the request.
[WC-OMIT-2](../wc-omit-2/design.md) crosses requests with replies so that no such rule beats chance.
