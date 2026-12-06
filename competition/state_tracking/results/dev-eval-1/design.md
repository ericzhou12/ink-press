# The first development evaluation of the trained adapters

Written on December 6, before any reply of this evaluation existed.

## Roster and settings

`evaluate.py --split dev --item-seed 0 --n-sets 10`: 60 development items in 10 sets, SHA-256
`90249d67…d9dda6cf`, passed as `--expect-sha256` so that no other items are scored. No prompt of it is in the
training pool or in the second probe's items. Minimal reasoning effort, a limit of 768 generated tokens,
temperature 0.7, in the Halo image on one H200, one request at a time.

## Models

| Label | Model |
|---|---|
| release | the untrained release |
| e-grpo-1 | offline GRPO on the pool with the token credit |
| e-sft-2 | supervised on the pool's best right reply to each prompt |
| c1-sft-2 | supervised on the interpreter's scratchpad written at every step |
| c2-sft-2 | supervised on the scratchpad written at every second step |

All five answer the roster at sampling seed 0. Seeds 1 and 2 are run only for the release and for the adapters
carried forward, since a reasoned reply of the release takes about a minute here.

## Readouts and rules, fixed here

- For each model, `budgets.by_budget`: the share right, the mean credit with its interval over sets, the share
  right within each cap, the cut-off replies, and the mean generated tokens.
- `compare.py` for each adapter against the release, and for e-grpo-1 against e-sft-2: the paired difference in
  credit on the same items and seed, with what each side is missing.
- An adapter is carried forward if its share right is no more than two points under the release's and its
  paired difference in credit from the release has an interval over sets above zero.
- The cut in tokens is reported as one less the adapter's mean generated tokens over the release's, on the same
  roster. Eric's aim is a cut of half or more with the share right kept.
- The registered comparison of RL against supervised training is e-grpo-1 less e-sft-2. The two compact
  adapters are supervised training on text a program wrote and are reported as that.

## What this is not

Development items, one seed to begin with, and no held-out item. An adapter carried forward still has to pass
the 100 general controls at default effort before any held-out item is touched. The release at effort 0.05,
the other untrained setup we named, is not in this round: the evaluator cannot yet pass a number to the
template.

## Money

On Eric's Modal. From 0.16 s a generated token: about $5 for the release, about $4 for each of the two pool
adapters and under $2 for each compact one, so about $17 for seed 0. Timeouts of 5,400 s for the first three and
2,700 s for the compact two.
