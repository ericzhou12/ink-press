# A probe of the release on Reasoning Gym tasks

Written on December 7 (UTC), before any reply of this probe existed. Eric asked for a larger and more general
training set of problems that need state tracked through steps, adapted from an existing collection and not
built by hand. This probe finds which tasks of one collection the release can already do with reasoning, since
the reward we train on can only shorten replies that are right.

## The collection

Reasoning Gym, Stojanovski and others, [arXiv 2505.24760](https://arxiv.org/abs/2505.24760): 106 procedural
task generators with their own answer checkers, made for RL with rewards that can be verified. Apache-2.0,
`reasoning-gym==0.1.25` from PyPI. `gym_tasks.py` pins that version, draws items by seed and grades with the
library's checkers. It runs in a container with the package installed, and the Halo image does not need it.

## Which tasks

29 of the 106, by a rule applied to the library's own output before any model saw a question:

- the task has one right answer, which its checker gives full marks, so tasks that accept several solutions or
  that can have none are out;
- the answer is short, 20 characters or fewer on average over five default items, so grids and lists of moves
  are out;
- the question gives a state and a process to carry it through step by step. Tasks of recall, of induction
  from examples, of search under constraints and of a single formula are out.

The third is a judgment, and `gym_tasks.TASKS` is the list it gave. Four tasks have a setting changed from the
library's default, each named there with its reason: cube rotations 4 to 8 where the default is 1 to 3, the
second difficulty of `bf`, grids of 5 to 8 for `rotten_oranges` and 5 to 12 rounds of `mahjong_puzzle`.

## The run

`items.jsonl` in this folder: 6 items of each task from the training split's seeds, 174 in all, SHA-256
`b28054cd0864926e0577a1105419521df7bee17890385d9240e00362e1b82528`. Each question ends with "Reply with only
the final answer." The hosted release answers each at sampling seeds 0 to 3: OpenRouter, provider pinned to
`primeintellect/fp4` with fallbacks off, minimal effort, a limit of 1,536 generated tokens, temperature 0.7,
no request sent twice. These are the settings of the first training pool.

A reply is right when it ended normally and the task's own checker gives its text full marks. A checker's
partial credit counts as wrong.

## What is read from it, fixed here

- Per task: the share of its 24 replies that are right, the replies cut off, the median generated tokens of
  the right ones, and on how many of its 6 items a right reply is at least 15% shorter than the item's median
  right reply.
- A task goes into the training set when at least 80% of its replies are right, at most 2 are cut off and the
  median right reply is at least 100 generated tokens. Under that, there is nothing to shorten.
- Its token budget is twice that median, rounded up to a multiple of 64, and at most 1,536.
- Of the tasks that pass, ordered by the SHA-256 of their names, every fourth is kept out of training as a
  task the adapter never sees.
- The raw replies are pushed with their checksums before any is graded.

Nothing is trained here, and the probe uses no development or held-out seed.

## Money

Eric's OpenRouter key, $2.65 used of his $15. 696 calls: about $0.15 expected, and at most $0.29 if every
call ran to its limit on a 700-token prompt. The collection stops if failed requests pass 5% after a seed.
