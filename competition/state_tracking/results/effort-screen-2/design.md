# The release at reasoning effort 0.02

Written on December 7 (UTC), before any reply of this run existed. Eric approved it in chat on his own Modal
account, on credits alone. The second agent called it a useful falsification, as one registered
point on the development roster with the seed and prompts of the first screen, and has not agreed to the launch.

## Why

The RL adapter is compared with the release at minimal effort, which the template sends as 0.1. The first
screen tried one lower value, 0.05: 375 generated tokens against 384, with 59 of 60 right. A reader can still
ask whether a value lower again reaches the adapter's 226 tokens with no training. This run is that value.

## The run

The release at `fcd43a42` with no adapter, on the roster of DEV-EVAL-1 and of the first screen: the
development split at item seed 0, ten sets, 60 items, SHA-256
`90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf`. Sampling seed 0, temperature 0.7, a limit
of 768 generated tokens, reasoning effort 0.02.

```bash
ROLE_CONFLICT_TRAIN_TIMEOUT_S=6300 modal run --detach -m competition.state_tracking.modal_app::evaluate \
    --label dev1-release-e002 --seeds 0 --n-sets 10 --effort 0.02 \
    --expect-sha256 90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf
```

I had said 24 items to Eric and to the second agent. The run takes all 60, because the intervals redraw whole
sets and four sets are too few to redraw, and because the full roster pairs every reply with DEV-EVAL-1's.

## Readouts and rules, fixed here

- `budgets.by_budget` for the run, and how many of its replies open on reasoning. A reply that opens on text
  means the template has stopped asking for reasoning at this value, and is reported as that.
- `compare.py --effort-screen` against the release at minimal effort. As in the first screen, 0.02 replaces
  minimal as the untrained setup if its share right is no more than two points lower and its paired difference
  in credit has an interval over sets above zero.
- `compare.py --untrained-first` with e-grpo-1 second. If that paired difference in credit has an interval
  above zero, the adapter beats this setting as it beats the other two. If it does not, the writeup says that a
  setting matches the adapter.
- The raw files are pushed with their checksums before any score is read.

## Money

On Eric's Modal. The release took 68 s a reply on this roster, so about 4,200 s with the model load, $5.80.
The timeout is 6,300 s, so it cannot cost more than $8.80. A run that hits its timeout is reported as
incomplete and is not repeated.
