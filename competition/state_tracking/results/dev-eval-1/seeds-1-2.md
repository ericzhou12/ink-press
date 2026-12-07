# Sampling seeds 1 and 2 on the development roster

Written on December 7 (UTC), before any reply at these seeds existed. [design.md](design.md) registered them
on December 6 for the release and for the adapters carried forward, and its readouts and rules apply unchanged.
This page adds what that design could not know.

## Why now

The submission manifest asks for at least three repeats of each side of the headline number, and the judges
run the eval command at three seeds. DEV-EVAL-1 and HELDOUT-1 are one sampling seed each. With seeds 1 and 2
the development roster holds what `evaluate.py` writes by default: 60 items at seeds 0, 1 and 2.

The two checks that could have changed the adapter are read. The release at effort 0.02 does not match it
(`results/effort-screen-2`), and the public math guard saw no loss (`results/math-guard-1`).

## The runs

The release at `fcd43a42` and e-grpo-1 at `checkpoint-71`, on the roster
`90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf`, minimal effort, a limit of 768 generated
tokens, temperature 0.7, one request at a time. The supervised adapter is not run at these seeds.

```bash
ROLE_CONFLICT_TRAIN_TIMEOUT_S=12300 modal run --detach -m competition.state_tracking.modal_app::evaluate \
    --label dev1-release-s12 --seeds "1 2" --n-sets 10 \
    --expect-sha256 90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf
ROLE_CONFLICT_TRAIN_TIMEOUT_S=8100 modal run --detach -m competition.state_tracking.modal_app::evaluate \
    --label dev1-e-grpo-1-s12 --seeds "1 2" --n-sets 10 --adapter e-grpo-1/checkpoint-71 \
    --expect-sha256 90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf \
    --expect-adapter-sha256 452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee \
    --expect-adapter-config-sha256 878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0
```

## Readouts

- `budgets.by_budget` for each model over its 180 replies, seed 0 included, with the mean credit and the mean
  generated tokens of each seed beside it.
- `budgets.paired_credit_difference` over the 180 pairs, whose interval redraws whole sets with all their
  seeds, and the same difference at each seed alone.
- The raw files are pushed with their checksums before any score is read.

## What it shows and what it does not

Three sampling seeds show that the result repeats on this roster. The roster is the one the adapter was carried
forward on, so this is not an independent confirmation: that is HELDOUT-1, on unseen wording at one seed. No
run here measures how much a second training run would differ.

## Money

On Eric's Modal, credits alone, with $109.80 metered and $0.00 billed before it. From the seconds of seed 0,
68 a reply for the release and 45 for the adapter: about 8,300 s and 5,500 s with the model loads, $19 for both.
The timeouts are 12,300 s and 8,100 s, so the two cannot cost more than $28.40. A run that hits its timeout is
reported as incomplete and is not repeated.
