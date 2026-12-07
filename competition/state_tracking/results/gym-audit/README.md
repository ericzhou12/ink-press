# Independent audit of the two Reasoning Gym screens

December 7, after the second screen at a95f3749. This audit leaves the two probe records
and all selection rules unchanged. All examples checked here use training seeds.

## A reproducible wrong key

In [probe 1](../gym-probe-1/items.jsonl), the interval from 20:39:11.846 to 20:43:51.712
is 279,866 milliseconds. The stored key for time_intervals item 0003 is 279,865.
All four samples gave the correct duration and were marked wrong. The generator computes
the fractional second in floating point and truncates it to integer milliseconds.

We drew the first 60 distinct training questions of that task with the probe settings and
checked all 12 millisecond questions by subtracting the displayed timestamps as integers.

| Training seed | Exact duration (ms) | Library key (ms) |
|---|---:|---:|
| 100003 | 279866 | 279865 |
| 100031 | 12608882 | 12608881 |
| 100038 | 2021735 | 2021734 |

Exclude this task from new training until the answer and accepted format can be checked
independently. Its date scorer also accepts extra numbers after a correct day count.
For the original screen, keep the registered 20/24 and disclose that all four failures
are the same key error.

## What reproduces

- The [first](../gym-probe-1/manifest.json) and [second](../gym-probe-2/manifest.json)
  file hashes match. Recreating the questions and using the native checkers reproduces
  all 1,008 saved grades. The first probe excluded 48 requests for two unstable tasks.
  The 17 budgets and 13/4 assignment reproduce.
- All 90 second-probe IDs recur in the first probe. Only three questions repeat verbatim,
  all in string_synthesis. For cross-probe comparisons, join on question hash and settings.
- In the selected 13 training tasks, 34 of 302 replies the library counted as correct
  exceeded their task's budget. With credit clipped at zero, six of 78 four-reply groups
  have zero credit throughout. Eight-sample training groups may differ.
- In the six candidate harder settings (ab, binary_alternation, count_bits, maze,
  rotten_oranges and string_insertion), 68 of 144 first-probe replies were cut off.
  This explains 68 of 75 misses. These settings were selected after observing the release.
  Use fresh questions and separate cutoff recoveries from completed wrong answers.

## Reproduce

With reasoning-gym 0.1.25 installed in an isolated environment, run
`python competition/state_tracking/results/gym-audit/verify.py` from the checkout.
The audit requires no inference, API key or network access.
