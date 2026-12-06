# Tracking state without writing it: RL on direct answers

Written on December 6, before any reply of this experiment existed. Eric asked for it in chat: run the silent
state tracking first, then validate whatever result stands out. It is exploration on development items. The
held-out roster of `results/heldout-1` and the second agent's sealed order set stay untouched, so that whatever
this finds can be checked on items nothing was chosen on.

## The question

The release tracks about two steps when it has to answer with no reasoning: its direct answers to chains cross
50% at 2.3 steps. Can post-training with a reward that only checks the answer move that horizon on the released
model, at its three passes?

## Data

`train_chain_items.jsonl` in this folder: 700 items in 100 chain sets from the train split, lengths 1, 2, 4, 6,
8, 10 and 12, every step of a list mattering, SHA-256 `0d82db93…ad5fe792`. No prompt of it is in the development
chains.

The pool is eight direct answers to each from the hosted release: effort none, a limit of 64 tokens, temperature
0.7, seeds 0 to 7, provider pinned to `primeintellect/fp4`, no request sent twice. 5,600 calls, which can bill
at most $0.20.

## Arms

- RL: offline GRPO with `pool.py --reward correct --effort none`. A group is a prompt whose eight answers
  hold both a right and a wrong one, reward 1 for the right number and 0 otherwise.
- Supervised: the right answer to exactly those prompts, trained on the answer's text alone, so that the text
  opener the rollout forced stays untrained in both arms. In a GRPO group every completion opens alike, so the
  opener gets no net gradient there.
- The release, untrained.

The last five sets are held out for validation. Both recipes are the ones of the efficiency experiment.

## Scoring

Direct answers to the 350 development chain items of the second probe (`ladder_items.jsonl`, `c6fee97c`), in the
Halo image with the text opener forced, two sampling seeds, for the release and each adapter. Reported: the
share right at each length with paired differences and intervals over sets, the length at which the share
right crosses 50%, and what each arm changed against the other.

## What would count as something

A share right at length 4 or 6 that is above the release's with an interval above zero. If the supervised arm
matches or beats the RL arm, that is reported as it is. A longer direct horizon is not a saving in tokens, and
nothing here is a claim about reasoning.

An adapter that looks worth carrying has to pass the 100 general controls at default effort, with its turns
still opening on reasoning, before anything else is built on it.

## Money

Hosted pool at most $0.20 on Eric's OpenRouter key. On his Modal, about $1 a training run and about $1.50 a
model for scoring: about $7, with $81.70 metered before it.
