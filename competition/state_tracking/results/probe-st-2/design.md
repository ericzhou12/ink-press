# The second probe of the untrained release

Written on December 5, before any output of this probe existed. It has not been launched. A launch needs the
word of the person who pays for it.

## What it asks

Three questions the first probe left open, each with a rule fixed here.

1. **Spread.** Do the right reasoned replies to one prompt differ in length? Offline GRPO with a credit for
   short right replies learns only from prompts where they do.
2. **Ladder.** How many steps does the release track in a direct answer when every step matters?
3. **Scale.** Does the release stay right with reasoning when the list grows to 24 and 48 steps, or to 8 bins?

## Inputs

All three files are in this folder, from the generator at `e30af776`.

| File | Items | SHA-256 | What it holds |
|---|---|---|---|
| `spread_items.jsonl` | 60 | `e401214e…41ed807` | the first 10 sets of the first probe's items, 10 at each depth |
| `ladder_items.jsonl` | 350 | `c6fee97c…ca3415e` | 50 chain sets: lists of 1, 2, 4, 6, 8, 10 and 12 steps that all matter |
| `scale_items.jsonl` | 90 | `90c075e6…bc1027d` | 5 sets each at 24 steps over 4 bins, 48 over 4 and 24 over 8 |

## Conditions

The hosted release `thinkingmachines/inkling-2-mini` on OpenRouter, provider pinned to `primeintellect/fp4` with
fallbacks off, temperature 0.7, collected with `competition.role_conflict.replies`.

| Collection | Effort | Token limit | Seeds | Requests |
|---|---|---|---|---|
| Spread | minimal | 1,536 | 0 to 7 | 480 |
| Ladder | none | 64 | 0 to 7 | 2,800 |
| Scale | minimal | 6,144 | 0 | 90 |

The scale limit is 128 tokens a step at 48 steps, four times what the release used a step in the first probe.
Any scale reply that ends at the limit is collected again at twice the limit, and both are reported.

## Money and stopping

- Payer: Eric's OpenRouter key. Nothing runs on Modal, Nebius or the MIT machine.
- Estimate $0.15. The first probe's 2,700 requests moved the key's usage counter by $0.065.
- Hard cap $1.00, read from the usage counter before the first collection and after each one.
- A collection stops if 5% of its requests have failed.
- The raw replies and their checksums are pushed before any reply is graded.

## Readouts and rules

- Spread, by `budgets.spread_of_right_replies`: among items with at least two right replies, the share where the
  shortest right reply is at least 15% shorter than the median right reply. Training on the token credit goes on
  if that share is at least half.
- Ladder, by `readout.by_depth`: the share right and the mixed items at each length. Training on direct answers
  is worth proposing if some length is 20% to 80% right with at least 30% of its items mixed.
- Scale, by `readout.by_length` and `budgets.by_budget`: the share right at each size with its interval, the
  finish status of every reply, and the tokens a step. A size where the release is under 95% right has room for
  an accuracy benchmark. If no size does, length and bin count are the wrong knobs.

The rules are screens for what to try next. No rule here is evidence that training works.
