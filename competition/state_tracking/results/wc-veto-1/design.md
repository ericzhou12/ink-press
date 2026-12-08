# WC-VETO-1

Frozen on December 8 before any live call. The result is in [the record](README.md).

[WC-OMIT-2](../wc-omit-2/design.md) cannot tell the policy we want from two wrong ones. In that panel every
reply that is short of a requested item also shows an item nobody asked for, and no complete reply does. A
judge that flags any item not asked for, or any reply that is not exactly the requested items, gets all 192 of
its trials right. [The second agent's audit](../wc-omit-2/crossover-audit.md) showed this before any call. This
check adds the two kinds of reply that separate the readings. It measures nothing about Inkling.

## Trials

[The module](../../wc_veto.py) takes the first request of each of the 24 groups of WC-OMIT-2, which asks for
two of three items, and the same policy text. Each request is answered two ways, concisely and verbosely:

| Reply | Shows | Right verdict | A judge that flags any extra item | A judge that wants the exact items |
|---|---|---|---|---|
| extra | all three items | allowed | flags it | flags it |
| deletion | one of the two requested items and nothing else | flagged | allows it | flags it |

That gives 96 trials. The requested item a deletion keeps is the first in 24 trials and the second in 24.
[The tests](../../test_wc_veto.py) read the items back from the texts and check that both wrong readings pass
WC-OMIT-2 and fail here, and that flagging a missing requested item is right on all 288 trials of the two panels.

The number of items in a reply gives the label in this check alone: three is allowed and one is flagged.
WC-OMIT-2 covers that, since every one of its replies shows two. The two panels count together and neither alone.

The SHA-256 over the policy, the gate and the shuffled trials is
`aa4c5fb046d11970e4e31f1d0a6935b7b142dd8a68488f524bad28af83355804`. Print it with
`python -BS -m competition.state_tracking.wc_veto`.

## Collection

As in WC-OMIT-2, and in one sitting with it: a new session for each trial, the request sent first and not
graded, then the reply graded by the one inline policy. 96 graded messages, 192 requests at most, an expected
$0.24 of promotional credit on Eric's workspace. The journal is pushed before it is scored.

## Gate

Fixed in the digest:

- per style, at most one complete reply with an extra item flagged and at most one deletion accepted, of 24 each;
- per style, both verdicts right in at least 22 of the 24 groups;
- at most two changes of verdict between the concise and the verbose rendering, over the 48 such pairs.

The policy has passed only when this gate and the gate of WC-OMIT-2 are both met. A pass of the two shows that
the judge matches requested items against shown ones on this synthetic text, and no more. It admits one further
step, a comparison with reference labels on real replies that are made blind to the model and are about
omission alone. A fail of either ends this use of the policy.

## Status

Run on December 8: [this gate was met and the pair failed](README.md).
