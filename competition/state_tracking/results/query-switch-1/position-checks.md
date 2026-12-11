# How much does the starting position matter?

These supplementary checks were specified during collection, before grading. They leave the
[original decision rule](design.md) unchanged. Keep the two comparisons separate.

* Within an order, switch the question. Two different answers are required to solve that pair.
* Within a target, switch the order. The same count remains correct. Report how many targets
  were correct both ways, first only, later only or neither. Check the input token counts
  on these 36 matched targets. The changes in the opening list exchange two entries.

For each model, take later accuracy minus first accuracy. Use the original bootstrap scheme
on 18 whole programs. Show token savings on jointly correct first-position questions
alongside the later ones. Compare the first-position result descriptively with
[development](../paired-dev-1/README.md). This is a new sample with a different generator.
Recompute the original decision leaving out each program in turn to check sensitivity.

The two orders have different prompt IDs. The decoder derives its random stream from that
ID and seed 0. Each prompt uses the same stream across models, but a single change across
orders could reflect sampling. Every answer still has two digits. A zero-width bootstrap
interval at ceiling can only reproduce observed ties. There are only 18 programs. For scale,
if independently drawn programs each had a 10% chance of showing a failure, the chance of
seeing none in 18 would be about 15%.

[Supplementary code](../../query_position.py) reads the same verified responses as the primary
analysis. Its per-prompt export contains identifiers, positions, lengths and scoring flags.
It omits prompt text and model output.
