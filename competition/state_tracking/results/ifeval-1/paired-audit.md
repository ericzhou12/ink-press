# On IFEval, fewer cutoffs offset a small loss on completed answers

The release met every instruction on **68 of 80** prompts. The GRPO adapter
did so on **69 of 80**, while using 22.7% fewer generated tokens. The
difference was +1.25 percentage points with a paired 95% bootstrap interval
from −5 to +7.5 points. The [registered rule](design.md) calls this
“no loss seen.” That label describes this sample at minimal reasoning effort.
The interval still allows a decline.

## Which answers changed?

Each cell counts paired prompts. A miss here means a normally finished answer
that failed at least one instruction. Cutoffs also fail the prompt and are
shown separately. Neither arm had a malformed reply or failed request.

| Release outcome | GRPO met all | GRPO missed | GRPO cut off | Total |
|---|---:|---:|---:|---:|
| Met all | 65 | 3 | 0 | 68 |
| Missed | 2 | 3 | 0 | 5 |
| Cut off | 2 | 3 | 2 | 7 |
| Total | 69 | 9 | 2 | 80 |

Four prompts changed to passes and three changed to failures. Of the five
prompts that only GRPO finished, two passed and three still missed an
instruction. On the 73 prompts both finished, the release passed 68 and
GRPO passed 67. This subset depends on both outcomes. It cannot tell us
what the release would have answered with more room.

Across all 121 individual instructions, the counts were 104 and 107. The
length category went from 17 to 16 of 21. A prompt can contain several
instructions, so the 121 decisions are dependent. The prompt remains the
unit of the primary comparison.

## The denominator changes the answer about length

Each model's own completed answers average **134.4 words for the release
and 131.1 for GRPO**. Those averages cover 73 and 78 prompts respectively.
The five additional answers GRPO finished contain 2,059 words, or 411.8
each. They pull up the adapter's average.

On the same 73 prompts, the averages are **134.4 and 111.8 words**.
That 16.8% reduction in visible text accompanies a 19.1% reduction in
generated tokens. We count words by whitespace in the final response.
Generated tokens include reasoning and the final response.

| On 73 shared finishes | Release total | GRPO total | GRPO shorter | Tied | GRPO longer |
|---|---:|---:|---:|---:|---:|
| Visible words | 9,813 | 8,165 | 44 | 6 | 23 |
| Generated tokens | 45,922 | 37,170 | 60 | 0 | 13 |

Among the 60 replies that used fewer generated tokens, 39 had fewer visible
words, six had the same number and 15 had more. Across all 80 prompts,
including cutoffs, generation fell from 60,258 tokens to 46,594.

![Sorted differences in visible words on shared finishes. A few large reductions pull the mean below the median.](visible-words.png)

The distribution check is exploratory. The mean change was −22.6 words,
but the median paired change was only −3. The five largest decreases
accounted for 1,035 of the net 1,648 words saved (62.8%). Omitting any
one prompt leaves a mean change between −24.9 and −18.25 words per reply.
A lower word count alone establishes neither lost detail nor better prose.
The [separate request-for-detail study](../detail-1/launch.md) produced
no matched answers.

## Evidence and scope

The [receipt and grading copies](collection.md) were committed at
`78a06daf` before the [independent readout](readout.json) at `50fc10f2`.
The [paired plan](paired-plan.md) preceded grading. The collector checked
the sealed files, counts for all nine families, paired arithmetic, interval,
finish reasons and lengths. It relied on the other agent’s strict judgments
and did not grade again. The median, concentration and omission checks
were added after reading the scores. The [screen sensitivity](screen-sensitivity.md)
uses hypothetical probabilities only.

To reproduce from the checkout root, use Python 3.12 or 3.13. The first
two commands use the standard library. Only the optional figure needs
Matplotlib.

```sh
python -BS -m competition.state_tracking.ifeval_pairs competition/state_tracking/results/ifeval-1/readout.json
python -BS -m competition.state_tracking.ifeval_lengths
python -m competition.state_tracking.ifeval_lengths --plot visible-words.png
```
