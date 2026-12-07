# The targeted edit failed the screen. Uniform scaling changed reply length.

On 36 new development questions, **all five models got all 36 right**. The
[registered edit](design.md) strengthened six late attention output projections.
It added five generated tokens across all questions. Its reasoning and final
answer matched the original text exactly on 33 of 36. It missed the required
0.02 improvement in credit and lost to two uniform controls. Keep the original
E-GRPO-1 checkpoint 71 as the candidate.

| Adapter | Correct | Mean generated tokens | Mean credit |
|---|---:|---:|---:|
| Original | 36/36 | 227.83 | 0.70334 |
| Six late projections ×1.25 | 36/36 | 227.97 | 0.70316 |
| All updates ×1.088908, matched edit size | 36/36 | 218.03 | 0.71611 |
| All updates ×0.5 | 36/36 | 279.47 | 0.63610 |
| All updates ×1.5 | 36/36 | 201.53 | 0.73759 |

All 180 requests completed normally, with no cutoffs, malformed replies or
missing grades. Thus all pairwise and five-way common-success subsets contain
the same 36 questions. There were zero accuracy gains or losses in every
contrast. For each correct reply credit is the fraction of 768 tokens left.

| Targeted edit minus control | Credit difference | 95% interval | Tokens saved by targeted edit |
|---|---:|---:|---:|
| Original | −0.00018 | [−0.00076, +0.00022] | −0.06% |
| Matched | −0.01295 | [−0.01917, −0.00770] | −4.56% |
| Half | +0.06706 | [+0.04778, +0.08326] | +18.43% |
| Strong | −0.03443 | [−0.04955, −0.02116] | −13.12% |

## A separate exploratory observation

Across the four uniform multipliers, higher values gave shorter mean replies.
Compared with the original, scaling all updates by 1.5 saved 947 of 8,202
tokens (11.55%). It shortened 34 replies, tied one, lengthened one and saved
tokens in each of the six sets. Even the uniform edit matched for distance
saved 4.30% over the original. Matching the size of a change therefore did
not match its effect on this sample.

The strongest control stood out after we looked at the results. The intervals
above resample six whole sets 2,000 times at one sampling seed. They do not
account for choosing among edits or establish accuracy on harder tasks.
A future confirmation would need fresh questions, a general ability check
and eligibility review. This is an edit to an existing RL adapter. The
[reward experiment](../rank-direction-1/README.md) tests the training objective.

## Evidence

The [raw records](raw) and [nine digests](raw/sha256.json) were pushed in
`2a4d65b6` before grading. The worker recorded 8,264.53 seconds on one H200.
At 16:11 UTC on December 7 the app meter showed $12.21 of the $23 reserved
and the workspace showed $0 billed. The meter can lag.

Rebuild the [readout](readout.json) from the repository root with the optional
worker dependencies installed.

```bash
D=competition/state_tracking/results/weight-edit-1
python -m competition.state_tracking.weight_audit "$D/raw" \
  --revision 7d7d8aff129c92076de46636d444f795bb7e6dfd | cmp - "$D/readout.json"
```
