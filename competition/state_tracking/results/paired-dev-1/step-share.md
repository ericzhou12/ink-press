# How much of a reply is its numbered steps?

About three quarters. On the 180 development replies of [the headline run](README.md), 74.7% of the characters
the release wrote sit on the lines of its twelve numbered steps, and 73.9% of the adapter's. The answer itself is
0.2% and 0.4%.

| | Release | Adapter |
|---|---:|---:|
| Replies | 180 | 180 |
| Replies that number every one of the twelve steps | 178 | 178 |
| Characters written, reasoning and answer | 184,920 | 97,711 |
| Characters on step lines | 138,096 | 72,160 |
| Share on step lines | 74.7% | 73.9% |
| Share that is the answer | 0.2% | 0.4% |

The adapter wrote 47% fewer characters. Its characters on step lines are 48% fewer than the release's and its
other characters 45% fewer, so the two parts shrank by about the same proportion.

## How it is counted

A step's line is a line of the reasoning that opens on a number from 1 to 12, with or without the word "Step"
before it. That is the rule of [the breakdown under the reward comparison](../rank-direction-1/text.md), which
counted tokens on 56 replies of two other adapters. This count is in characters, on the text of the saved
replies, and line ends are left out.

## Limits

I computed this on December 12, after the results, and no rule was fixed for it. A line that opens on a number
from 1 to 12 and is no step would be counted as one. The task was built so that answering it is tracking state,
so a high share is expected here, and the figure says nothing about how much of a reply is state tracking on
other tasks.

## Reproduce

From the repository root, with no model and no download:

```bash
python -m competition.state_tracking.step_share | cmp - competition/state_tracking/results/paired-dev-1/step-share.json
```
