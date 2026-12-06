# Compact scratchpads written by the interpreter

Written on December 6, before any model was trained on these rows. Nothing here has been scored.

## Why

Eric's aim for the study is to cut the tokens of a right answer by half or more by having the model write its
state less verbosely or less often. Choosing among the release's own replies cannot reach that: on the training
pool the best of eight right replies averages 282 tokens against 331, a cut of 15%. The release's traces run to
about 990 characters. The same twelve steps written as one short line a step take about 200.

## What is trained

`traces.py` writes the reasoning of an item from its program: after every k-th step, a line with the step's
number and each bin whose count changed, then the asked bin and its count. Every line is right because the
interpreter wrote it. Two supervised adapters, on the 300 training prompts of the pool with the same last three
sets held out, so 282 training rows and 18 validation rows each:

| Adapter | A line is written | Mean characters of the trace |
|---|---|---|
| C1 | at every step | 200 |
| C2 | at every second step | 153 |

Both use `inkling2-mini-sft-lora.yaml` at four epochs, as the supervised comparison of the efficiency
experiment does, and each reply is trained from its opener on.

This is supervised training on text a program wrote, and it is reported as that. It follows scratchpad training
(arXiv 2112.00114), with the trace shortened as in TokenSkip (arXiv 2502.12067) and stepwise internalization
(arXiv 2405.14838). A later stage could sample from one of these adapters and train on its own right and short
replies with offline GRPO, which would be a separate design.

## What it is scored on

The evaluation command of the efficiency benchmark on development items, with the release and the two adapters
of the efficiency experiment on the same roster. A compact adapter is worth carrying forward if its share right
is within two points of the release's and its mean credit is higher. Writing at every second step asks the
model to carry two updates without writing, where the release's direct answers are right 62% of the time on
two-step chains, so C2 is the one that may lose accuracy.

Before any held-out item is touched, a compact adapter that goes forward has to pass the 100 general controls
at default effort. An adapter taught to write twelve short lines may write too little on an ordinary request.
