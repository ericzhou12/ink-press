# Does the saving survive a change of target?

**Yes on the later targets. The full accuracy check failed by one pair.** On 36 questions
about a bin listed second, third or fourth, both models got every answer right. The
Inkling 2 Mini GRPO adapter used 40.7% fewer generated tokens. On 36 questions about
the first bin, the adapter made one mistake and the original model made none.

The original task always asks for the first bin in the starting list. A model that
ignores the final question could still score well. Here we kept the history fixed
and asked about two bins with different answers. We then swapped their places in the
opening list and asked both questions again. The 18 fresh histories give 36 orders,
72 prompts per model and one sample per prompt. Each history has twelve operations.
The two answers require equal numbers of arithmetic and routing steps.

![Generated tokens on all 72 prompts, with the single wrong answer marked on the first-position panel.](tokens.png)

## What changed on the same prompts?

| Target in the starting list | Original correct | GRPO correct | Original mean tokens | GRPO mean tokens | Tokens saved |
|---|---:|---:|---:|---:|---:|
| First | 36/36 | 35/36 | 371.1 | 221.9 | 40.2% |
| Second | 12/12 | 12/12 | 337.4 | 202.7 | 39.9% |
| Third | 12/12 | 12/12 | 363.7 | 214.5 | 41.0% |
| Fourth | 12/12 | 12/12 | 409.8 | 241.2 | 41.1% |
| **All later positions** | **36/36** | **36/36** | **370.3** | **219.4** | **40.7%** |
| **All prompts** | **72/72** | **71/72** | **370.7** | **220.7** | **40.5%** |

The adapter was shorter on every prompt. It used 15,889 tokens against 26,690 overall,
including the wrong answer. On the 71 questions both models solved, it saved 40.5%.
On joint successes the saving was 40.3% for first targets and 40.7% for later targets.
For scale, the [original development comparison](../paired-dev-1/README.md) saved 41.5%
across three sampling seeds. These are different samples.

## Can the model answer both questions about the same history?

The [registered test](design.md) required all three conditions below.

| Condition | Observation | Result |
|---|---|---|
| Solve at least as many two-question pairs as the original | 35/36 against 36/36, one loss and no gains | Failed |
| Get at least as many later targets right | Both got 36/36 | Passed |
| Save at least 20% on later targets both solved | 7,900 against 13,330 tokens on 36 questions | Passed |

The original solved all four questions on 18 of 18 histories. The adapter did so on
17 of 18. Neither model repeated the same answer across the two targets or returned
the other queried bin's count. No reply was cut off or malformed.

The [sole error](example.json) occurred in history 12, order 0. The question asked
about fjord. At step 10, fjord received krill's eight units. Step 11 doubled them to
16. The last step changed only krill. The adapter returned 20, krill's final count.
The other queried bin, amber, held 17. The adapter answered 16 when fjord was listed
third. The coincidence with krill's count does not tell us why it failed.

## How much can we infer?

A model that always returns the first bin's final count would miss all 36 later
questions. The observed answers rule out that simple shortcut on this sample. The
experiment cannot tell whether the adapter tracks all bins, selectively follows
dependencies, or uses another strategy. The sample is too small to establish equal accuracy.

* Holding the question fixed, the original was right in both orders for 36 targets
  and the adapter for 35. The adapter got one target right only when listed later.
  Reordering changed no prompt token count. Different prompt IDs change the sampling
  stream, so an individual reversal could reflect decoding noise.
* The descriptive 95% interval for later token savings was 36.2% to 44.7%.
  The interval for the change in fully solved pairs was −8.3 to 0 percentage points.
  We resampled whole histories 10,000 times within dependency depths 2, 4 and 6.
  Tied perfect scores on later targets give the bootstrap no errors to resample.
* Omitting one history at a time gave 39.6% to 41.8% savings on later targets.
  Only omitting history 12 reversed the registered verdict. All 18 histories count.
* This is a development diagnostic with two-digit answers, a familiar wording,
  one training checkpoint and sampling seed 0. The frozen benchmark is unchanged.

## Evidence and reproduction

Six parallel H200 workers each ran the original, then unmerged E-GRPO-1 checkpoint 71,
on the same twelve prompts. Halo hopper-1.3.0, minimal effort, temperature 0.7, limit
768 generated tokens. All 144 requests completed on the first attempt. A separate
solver replayed the displayed English and agreed with every recorded grade.

The six workers ran for 9,297.54 seconds in total. The app stopped at 20:59 UTC
on December 11 with zero workers left. Modal's hourly export at 21:03 UTC attributed
$13.89 in metered usage to this app on Rex's account. The workspace showed $0 billed.
The two accounts have separate grants.

The private branch records the design and launch at `d44af484`, the primary scorer
at `97a76779` and the [supplementary analysis](position-checks.md) at `cb5ebfef`.
[Six archive receipts](receipts.json) were committed at `c6c906d8` before grading.
The [measurements](measurements.jsonl) contain counts and flags without model text.
The [chart](../../query_figure.py) uses these rows. They reproduce the [primary comparison](readout.json)
and [position checks](position.json). The worked example pairs two numeric answers per model from the sealed
records with the simulator counts after steps 9 through 12. It includes no generated reasoning.
Rechecking raw outputs against their hashes requires the separate private archives.

From the repository root, the following command checks the generated questions and
recomputes the comparisons from the recorded measurements without running a model.

```sh
python3.13 -B -m pytest -q -c /dev/null -p no:cacheprovider \
  competition/state_tracking/test_query_text.py \
  competition/state_tracking/test_query_results.py
```
