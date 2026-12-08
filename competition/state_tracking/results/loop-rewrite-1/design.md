# LOOP-REWRITE-1 proposal for a separate variable-loop diagnostic

Prepared before generation. No job has started. This study leaves the competition
adapter and its reported results unchanged.

Does increasing the number of internal passes help more when an A::B program
needs five parallel rewrite rounds than when it needs three? These rounds
describe one way to solve the task. A [linear scan](../rewrite-depth-audit/README.md)
also works. This comparison cannot establish how the model reasons.

## Questions

The [generator](../../rewrite_pairs.py) implements the four A::B rules from
[Reasoning Gym 0.1.25](../gym-probe-1/design.md) with a new prompt. It enumerates
ten-symbol programs. It excludes the earlier ten-symbol probe questions and
one-symbol substitutions, including reflections with facing flipped and A/B
renamings. The other probe and general transfer used five-symbol programs.

Each pair matches the input symbol counts, total swaps and deletions, first
round swap and deletion counts, initial inversions, peak pending symbols in
the linear solver and answer length. Both answers require reordering. Two more
flags match within a pair, whether both endpoints survive unchanged in position
and whether deleting a contiguous block and sorting by facing can give the answer.
Programs have different answers within a pair.

Nine symbols proved unsuitable. In 184 of 206 eligible pairings only the deeper
answer could be copied by deleting symbols in place. At ten symbols, the controls
above leave 204 pairings. Connect programs that can pair after collapsing mirrors
and A/B renamings. Take at most one pair from each connected component.

The deeper answer repeats its most frequent symbol more often in 136 of those
204 pairings. It never repeats it less often. We therefore prioritize pairs
whose answers have **identical symbol counts in a different order**, first within
components and then across them. SHA-256 breaks ties at each stage.

- Primary comparison uses all 14 available components with matched answer counts,
  seven each with answers of length six and eight.
- Ten further pairs, five of each answer length, lack this last control. Report
  them separately. They cannot enlarge the primary sample.

The [48 prompts](inputs.jsonl) carry opaque IDs and a single user message each.
Their SHA-256 is `5724888aa6ab09aefa10c50655f06962c85cd60facbe5e01103061752534880f`.
The sorted list of item IDs, pair digests, rounds and correct outputs has SHA-256
`6dbb646a386749e305458c40b45afd865b1a8aa5cee5fd01a7a3e424b99eee88`.
Regenerate both digests with `python -BS -m competition.state_tracking.rewrite_pairs > /dev/null`.
Only the prompts go to a collector. Keep grading separate until the complete
raw archive and checksums are committed.

## Proposed comparison

Use [TML-d24-varloop-research](https://huggingface.co/thinkingmachines/TML-d24-varloop-research)
at revision `422ff4f8301c1e26ffbc3ec999a16f4bb450e78c` without any adapter.
Hold the inputs, weights and direct text opener fixed. Use effort zero, greedy
decoding, one question per request in file order and a cap of 64 generated tokens.
Verify actual layer visits and cache positions at one, three and five passes.
No retries. Preserve incomplete runs without scoring a partial panel.

Count a normal, well-formed stop as correct only if its whitespace-separated
symbols match the complete answer in order. A cutoff or malformed reply is
wrong. Record each separately. For each primary pair, take the change in
correctness from one to five passes on the deeper program and subtract the
same change on its shallower partner. Average these 14 differences. Positive
values favor larger gains on the deeper side. Show all flips and ties, the
three-pass control, both lengths, generated tokens and elapsed time. Keep the
ten additional pairs separate under the same calculation.

This is descriptive. One pass uses weights post-trained at three passes.
The checkpoint differs from Inkling 2 Mini. This study cannot measure an RL
effect, establish equivalence or select a replacement for the submission.
