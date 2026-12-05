# The second probe of the untrained release

Written on December 5, before any output of this probe existed, and revised the same day after the second
agent's review. Nothing here has been launched. Each request below needs its own approval from the person who
pays for it.

## The three requests

| Request | What it asks | Items | Calls | Most it can bill |
|---|---|---|---|---|
| 1. Spread and prompt baseline | Do right reasoned replies to one prompt differ in length, and how short does one added sentence make them? | `spread_items.jsonl`, `spread_items_drafted.jsonl` | 540 | $0.21 |
| 2. Ladder | How many steps does the release track in a direct answer when every step matters? | `ladder_items.jsonl` | 2,800 | $0.10 |
| 3. Scale | Does the release stay right with reasoning at 24 and 48 steps, and at 8 bins? | `scale_items.jsonl` | 90 | $0.14 |

Request 1 comes first. The other two answer separate questions and wait for it.

## Inputs

All files are in this folder, from the generator at `e30af776`.

| File | Items | SHA-256 | What it holds |
|---|---|---|---|
| `spread_items.jsonl` | 60 | `e401214e…41ed807` | the first 10 sets of the first probe's items, 10 at each depth |
| `spread_items_drafted.jsonl` | 60 | `82dcb036…49c1c00` | the same items with one sentence added to the system message by `prompt_baseline.py` |
| `ladder_items.jsonl` | 350 | `c6fee97c…ca3415e` | 50 chain sets: lists of 1, 2, 4, 6, 8, 10 and 12 steps that all matter |
| `scale_items.jsonl` | 90 | `90c075e6…bc1027d` | 5 sets each at 24 steps over 4 bins, 48 over 4 and 24 over 8 |

## Conditions

The hosted release `thinkingmachines/inkling-2-mini` on OpenRouter, provider pinned to `primeintellect/fp4` with
fallbacks off, temperature 0.7, collected with `competition.role_conflict.replies --retry-rate-limits-only`. With
that flag a request is sent again only after an HTTP 429, which generated nothing, so no request is billed twice.

| Collection | Effort | Token limit | Seeds | Calls |
|---|---|---|---|---|
| Spread | minimal | 1,536 | 0 to 7 | 480 |
| Prompt baseline | minimal | 1,536 | 0 | 60 |
| Ladder | none | 64 | 0 to 7 | 2,800 |
| Scale | minimal | 6,144 | 0 | 90 |

A scale reply that ends at its limit is reported as cut off. Collecting it again at a larger limit would be a
fourth request.

## Money and stopping

- Payer: Eric's OpenRouter key. Nothing runs on Modal, Nebius or the MIT machine.
- The provider lists $0.06 a million prompt tokens and $0.24 a million output tokens, read from OpenRouter's
  endpoint list on December 5. The most a request can bill is every call at its largest prompt and its full
  token limit: 323 prompt tokens for the base items as measured in the first probe, and assumed figures of 345
  with the added sentence, 330 for the chains and 1,200 for the 48-step lists.
- Expected cost of request 1 is $0.06, from the first probe's 372 output tokens a reasoned reply.
- Each collection runs one seed at a time. After each seed the failed requests are counted, and the collection
  stops if they are more than 5% of the requests sent so far.
- The key's usage counter is read before the first call and after each collection. It can lag, so the bound
  above is the limit that holds, and the counter is the receipt.
- The raw replies and their checksums are pushed before any reply is graded.

## Readouts and rules

Length is read only on replies that are the bare right number with a normal stop. Cut-off, wrong and failed
replies stay in every denominator they belong to and are counted in the report.

**Request 1**, by `budgets.spread_of_right_replies` and `budgets.by_budget`, with every count taken over all
60 scheduled items:

- eligible items, with at least two right replies;
- wide items, whose shortest right reply is at least 15% under their median right reply, and the median of that
  gap over eligible items;
- items whose right replies earn two different credits;
- qualifying items, which are wide and have two credits, as a share of all 60 with its interval over sets;
- for the prompt baseline against seed 0 of the spread on the same items: the paired difference in the share
  right and in generated tokens, the mean credit, and the prompt tokens the sentence adds.

Training on the token credit goes on if at least 30 of the 60 items qualify. Wide alone is not enough: two
right replies that both run past the largest budget can differ by 15% and still earn nothing. If fewer than 48
items are eligible, the report says that the release's reasoning was too unreliable for the screen and no
training is proposed from it. If the added sentence alone lifts the mean credit by 0.10 or more with the share
right within two points, the release with that sentence becomes the comparison to beat, and the pool is sampled
with it only after the spread has been confirmed under it.

**Request 2**, by `readout.by_depth`: the share right and the mixed items at each length. Training on direct
answers is worth proposing if some length is 20% to 80% right with at least 30% of its items mixed.

**Request 3**, by `readout.by_length` and `budgets.by_budget`: the share right at each size with its interval,
the cut-off replies and the tokens a step. A size where the release is under 95% right has room for an accuracy
benchmark. If no size does, length and bin count are the wrong knobs.

The rules are screens for what to try next. No rule here is evidence that training works.

## What follows request 1

Both agents agreed on these branches on December 5, before any output existed. Each later step is its own
request with its own approval.

- The spread qualifies and the sentence adds under 0.10 credit. Then the pool is sampled at minimal effort with
  the plain prompt, and the RL adapter and its supervised comparison train on it.
- The spread qualifies and the sentence adds 0.10 or more with the share right within two points. Then the
  release with the sentence is the untrained setup to beat. The pool holds replies sampled under the plain
  prompt and under the sentence, and every one is trained under the plain prompt, so the adapter has to write
  the short style without being asked. The sentence is a source of candidate replies: their sampling
  probabilities are not the plain prompt's. `pool.py` keeps each reply's source and seed.
- The spread fails. If fewer than 48 items are eligible, the mistakes, failed requests and cut-off replies
  are read before anything is widened. Otherwise the same two-source pool is collected on the 60 items at one
  effort, and both gates are rerun on the mixture, with the share right and the spread of credit reported by
  source. Another effort setting is a separate development probe that needs its own reason.
- The mixture fails too. Then there is no efficiency training. Nothing else starts by default: the ladder and any training
  on direct answers are the team's decision.

A result is the RL adapter beating both its supervised comparison and the strongest frozen untrained setup on
paired credit, with the share right inside the guard. Matching the release with the sentence from the plain
prompt supports a narrower claim, that the short style no longer needs the sentence, and does not show an
advantage over prompting.
