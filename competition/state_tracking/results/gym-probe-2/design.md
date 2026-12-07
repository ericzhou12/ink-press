# A second probe, at easier settings

Written on December 7 (UTC), after [GYM-PROBE-1](../gym-probe-1/design.md) was graded and before any reply of
this probe existed.

## What the first probe showed

Of 27 tasks graded, 10 passed the screen. Two were too short to shorten: `chain_sum` at a median of 60 tokens
and `gsm_symbolic` at 94. `leg_counting` was right 11 times in 24 with no reply cut off, which is a matter of
knowing how many legs an animal has. The other 14 failed because the release ran out of its 1,536 tokens or
answered wrong: `ab`, `bf`, `binary_alternation`, `bitwise_arithmetic`, `circuit_logic`,
`color_cube_rotation`, `count_bits`, `game_of_life_halting`, `mahjong_puzzle`, `maze`, `rotten_oranges`,
`string_insertion`, `string_manipulation` and `string_synthesis`. They are most of the tasks in which a state
is rewritten step by step, which is the kind the training set is meant to hold. Two more tasks,
`isomorphic_strings` and `ransom_note`, were not graded: the library gives a different question for the same
seed from one process to the next, so their items could not be drawn again. They are out of the list.

## What this probe asks

Whether those 14 tasks, and `chain_sum` made longer, pass the same screen at a setting that asks for fewer
steps. [tasks.json](tasks.json) holds one setting for each, chosen before any reply and not changed after:
shorter programs and strings, fewer rotations and rounds, smaller grids and numbers, and for `chain_sum` six to
ten terms where the default is two to six. `gsm_symbolic` and `leg_counting` are not tried again.

## The run

`items.jsonl`: 6 training-seed items of each of the 15 tasks, 90 in all, SHA-256
`82eb0d7af93e4e82229a030541eb5a5aa8fc2d2d7502bc69f67397d4b0c40da9`. The hosted release answers each at
sampling seeds 0 to 3 with the first probe's settings: provider pinned to `primeintellect/fp4`, minimal
effort, a limit of 1,536 generated tokens, temperature 0.7, no request sent twice.

## What is read from it, fixed here

- The first probe's screen, unchanged: at least 80% of a task's 24 replies right, at most 2 cut off, and a
  median right reply of at least 100 generated tokens. The budget is twice that median, rounded up to a
  multiple of 64, and at most 1,536.
- A task that passes here enters the training set at this probe's setting. One that fails is left out, and no
  third setting is tried.
- The held-out rule is applied once, to the tasks that passed either probe: in the SHA-256 order of their
  names, every fourth is kept out of training.
- A task that passed here has a harder version, the first probe's setting, which the release mostly fails
  inside the token limit. Those versions are kept for testing whether an adapter trained on the easier ones
  finishes more of them.
- The raw replies are pushed with their checksums before any is graded.

## Money

Eric's OpenRouter key, $2.77 used of his $15. 360 calls: about $0.08 expected, at most $0.15.
