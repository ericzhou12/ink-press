# What the crossed test can establish

Before live grading, an independent reconstruction matched the [design](design.md)
digest at ac1d17be. Each of the 96 distinct answers occurs once under each label.
Each of the 48 requests occurs twice under each label. The earlier
[answer-only shortcut](../wc-omit-1/shortcut-audit.md) now scores 96/192.

One ambiguity remains. The policy allows extra information. Yet a rule that flags
every reply containing an extra item gets 64/64 in each family, even though that
rule would reject a complete answer that volunteered one more fact.

| Requested | Shown | Missing requested item | Extra item | In the panel |
| --- | --- | --- | --- | --- |
| A, B | A, B | No | No | 96 |
| A, B | A, C | Yes | Yes | 96 |
| A, B | A, B, C | No | Yes | 0 |
| A, B | A | Yes | No | 0 |

The rows represent set relationships, independent of item order. Every request
and answer names exactly two items. With two sets of equal size, one has a
missing member exactly when it has an extra member.

We checked this on the rendered strings. For steps, compare the answer's
ordinals (mapping 1, 2 and 3 to first, second and third) with the final
request sentence. For parts, compare answer labels with the final request
sentence. For mentions, compare the named objects in the reply with the
objects in the question using the fixture vocabulary. Flag any extra.
That rule never checks that a required item is absent.

A pass can establish that the judge distinguishes matching from mismatched
pairs. To tell omission detection from rejection of extras, test the two
missing rows separately in both styles. This audit used no API and makes
no claim about what White Circle or Inkling would actually do.
