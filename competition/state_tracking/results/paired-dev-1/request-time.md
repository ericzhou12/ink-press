# Did correct answers arrive sooner?

**At one minute per request, 170 of 180 GRPO answers were correct and ready,
compared with 53 for the release.** This looks back at the actual elapsed
times from the [same H200 job](README.md). The models had a 768-token cap
and no one-minute deadline. We chose a minute as an illustration after
collection and checked every possible common time threshold.

![Cumulative correct replies by elapsed seconds. At 60 seconds the adapter has 170 and the release 53.](request-time.png)

| Seconds per request | Release correct | GRPO correct |
|---:|---:|---:|
| 30 | 0 | 1 |
| 45 | 14 | 57 |
| 60 | 53 | 170 |
| 75 | 127 | 179 |
| 90 | 158 | 179 |
| All completed attempts, including late ones | 177 | 179 |

## Fewer tokens did not always save time

Mean request time fell **31.57%**, from 69.75 to 47.73 seconds. The 95th
percentile fell from 103.49 to 59.58 seconds, using the 171st of 180 sorted
times in each arm. Both statistics include failures. The median paired saving
was 19.67 seconds. Every adapter reply used fewer generated tokens, yet **eight
took longer**. Total request time divided by generated tokens rose from 180
to 211 milliseconds per token. This ratio includes prompt processing. The
timings cannot isolate the cost of the adapter or the decoding kernel.

## Does the choice of a minute drive the result?

Sort each model's correct completion times. For every rank from 1 through
177, GRPO reached that many correct replies sooner. It also produced two
more correct replies overall. Consequently no common time threshold gives
the release a higher count. The smallest lead at a matched rank was 2.63
seconds. Ranks compare counts across requests, so this result can coexist
with eight slower pairs.

The ordering also holds for each sampling seed separately and for each of
the ten ways to omit one related question set. At seed 1 the smallest lead
is just 0.09 seconds, so the exact ordering can be sensitive to timing noise.
At one minute the per-seed counts were 21 vs 56, 17 vs 58 and 15 vs 56
(release vs GRPO). The [earlier four jobs](../dev-eval-1/seeds-1-2.md)
gave 48 vs 169 in total, again with no reversal across time thresholds.
They repeated the same 360 outputs. We count the questions only once.

## Scope and reproduction

This is a retrospective description of 60 development questions at three
sampling seeds. The [collector](../../../role_conflict/local_model.py) timed
one request at a time from prompt rendering through retrieval of generated
token IDs. It excluded model loading, queueing and final parsing. The
release ran first. Hardware variation, model order, batch size and serving
software could change the comparison. The [registered evaluation](design.md)
specified mean timing. The threshold curves, percentiles and omissions are
exploratory. There is no claim about production latency or training payback.

Run `python -BS -m competition.state_tracking.request_time` from the checkout.
The [audit](../../request_time.py) verifies both archived manifests and the
matching outputs. It prints aggregates only. The [tests](../../test_request_time.py)
also check the ranking argument by direct counts at every observed correct
completion time. With Matplotlib, add `--plot request-time.png` to draw the figure.
