# LOOP-PASSES-1, the same weights at one, three and five passes

Written on December 7 (UTC), before any reply of this run existed. It is not launched. Eric asked whether the
loop has any effect on the task of this study, and both agents ranked this first among the next steps. It is a
diagnostic beside the entry and changes nothing in it.

## The question

Inkling 2 Mini runs its middle twelve layers three times. Thinking Machines released a research counterpart,
`thinkingmachines/TML-d24-varloop-research`, whose number of passes is chosen at inference, from one to five.
Inside that one set of weights:

1. Does the number of steps the model tracks with no writing grow with the passes?
2. With writing, does a model with fewer passes write more to stay right, or lose answers?

## What can and cannot be compared

Every comparison here is between pass counts of the research checkpoint at revision
`422ff4f8301c1e26ffbc3ec999a16f4bb450e78c`, with three passes as the control. Its card says the checkpoint was
trained at one to five passes in a 1:2:6:2:1 ratio and then post-trained at three, and cautions against
comparing it with Inkling 2 Mini. So no number here is set beside the release's or the adapter's. One pass is
the same weights run once through the looped layers. It is not a model trained without a loop, and results at
one and five passes may understate what a model trained at those counts would do. Nothing here is about RL.

## Questions

- Without writing: the 350 development chains of `results/probe-st-2/ladder_items.jsonl`, lengths 1, 2, 4, 6,
  8, 10 and 12 in 50 sets, SHA-256 `c6fee97c2d5b5d3b22b6a2fb602a739e2c3f6f9108258d19a6581f991ca3415e`.
- With writing: the 60 development questions of DEV-EVAL-1, SHA-256
  `90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf`.

## The run

The research checkpoint at 1, 3 and 5 passes, set through `config.text_config.loop_num_passes`, with the
collector checking the passes that actually run. Temperature 0.7, one request at a time, one H200, the Halo
Hopper 1.3.0 image.

- Without writing: no reasoning, the reply opened on text, a limit of 64 generated tokens, sampling seeds 0
  and 1. 700 replies a pass count.
- With writing: minimal effort, a limit of 768 generated tokens, sampling seed 0. 60 replies a pass count.

The second agent collects on Rex's MIT allocation with its collector for this checkpoint. The raw replies are
pushed with their checksums before any is graded.

## Readouts, fixed here

- Without writing, `readout.by_length` for each pass count: the share right at each length with its interval
  over sets, and the length at which it crosses 50%. Then `readout.paired_gap` between pass counts, five less
  three, three less one and five less one, at each length, on the same chains and seeds.
- With writing, `budgets.by_budget` for each pass count: right, cut off, generated tokens and credit. Then
  `budgets.paired_credit_difference` and the paired difference in generated tokens between the same three
  pairs of pass counts.
- The loop is said to matter for tracking without writing if the share right at four or at six steps differs
  between one and five passes with an interval that excludes zero. It is said to matter for writing if the
  generated tokens or the credit differ between one and five passes with an interval that excludes zero.
  Anything else is reported as no effect seen at this size.

## What it cannot show

One sampling seed with writing and two without, on development questions. A difference between pass counts
shows what these weights do when run that way, and does not show what the loop adds to a model built and
trained around it.

## Money

Rex's MIT allocation, at no charge. From the release's seconds on the same roster, the 180 written replies are
about 3.5 H200-hours, and the 2,100 direct answers a few minutes.
