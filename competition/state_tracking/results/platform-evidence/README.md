# Evidence behind the platform totals

Private reporting ledger through December 10 ET. The study meters below belong to Rex only. Eric's training and evaluation usage is separate. These figures cover the resources Rex used to test the claims. Eric's workspace covered training the submitted adapter.

| Rex's Modal work | Metered USD | What it established |
|---|---:|---|
| [Paired development](../paired-dev-1/README.md) | 31.36 | 360 replies reproduced across job layouts on text, reasoning, finish reason and both token counts. Generated token IDs were not compared. Count the sample once. |
| [Reward assignment](../rank-direction-1/README.md) | 30.71 | Same pool and reward multisets. Favoring short, shuffled or long correct replies produced means of 222, 393 and 594 tokens. One shuffle and one training seed. |
| [Weight editing](../weight-edit-1/README.md) | 12.21 | The targeted change failed its screen. The submitted adapter stays at original strength. |
| [Held-out comparison](../heldout-1/README.md) | 19.29 | Three scored jobs, including two timeouts. Across all 60 questions, worst-case mean credit gains for RL are +0.1599 over release and +0.1421 over supervised, rounded. These bounds concern missing replies, not sampling uncertainty. |

The four rows above total **$93.57** after adding the unrounded app costs and rounding once. The held-out row sums the release, GRPO and SFT meters ($7.09329005, $4.77214735 and $7.42627093). The separate heldout-model app is excluded. Interrupted pilots, setup and other usage are outside this subtotal. The workspace billing summary showed $97.38 of application credits applied and $0 billed before the new run. The per-app hourly export and monthly summary can differ. Do not assign the difference to a study or add the subtotal to the workspace total.

[GYM-SFT-1](../gym-sft-1/launch.md) separately used $16.51 of the $25 reservation. It finished all 120 requests with $0 billed to the workspace. The [supervised comparison](../gym-sft-1/paired-audit.md) missed its accuracy requirement. On the 100 primary questions GRPO used 15.5% fewer tokens but answered three fewer correctly. The 20 controls stayed separate.

[TWO-SOURCES-1](../two-sources-1/collection.md) used a further $17.45 of a $26 reservation. The hourly export still showed $17.45155485 at 11:20 UTC on December 9, after the app stopped at 10:50 UTC. The H200 worker spent 11,821 seconds collecting 160 replies. The workspace showed $0 billed. IFEVAL-1 was still running at that reading and is excluded from these study amounts.

[IFEVAL-1](../ifeval-1/collection.md) ran on one H200 for 20,907 seconds of worker time,
collecting 160 replies. The app stopped at 12:28:43 UTC on December 9. Its hourly meter
went from $30.84233587 just after shutdown to $30.84629143 at 12:30 UTC, or **$30.85**
against the $45 reservation. The workspace still showed $0 billed. This reading
includes seven hourly buckets and can change as metering settles.

## December 11 follow-ups

The [XRD adapter](../xrd-transfer-1/adapter-follow-up.md) ran on one H200 for 958.27 seconds.
The December 12 app export shows $1.43786127 for these 16 requests. The release pilot ran
separately on Eric's OpenRouter account.

[QUERY-SWITCH-1](../query-switch-1/README.md) used six H200 workers on Rex's account for 144
requests. The [receipts](../query-switch-1/receipts.json) sum to 9,297.54 worker seconds.
The app stopped at 20:59 UTC. At 21:03 UTC the hourly app report read $13.89 metered and the
workspace showed $0 billed. This study falls outside the December 10 totals.

The Modal app export for Rex totals $182.25613057 through December 10 ET and $15.87753666
after that cutoff through the December 12 check. The latter includes the two follow-ups and
$0.55039256 from the end of an earlier job. The export totals $198.13, including setup and
interrupted jobs. The monthly app summary showed $198.11 and $0 billed. These are two views
of the same workspace. Neither figure should be added to the individual study costs.

## How long the headline comparison took

On the single H200 in [PAIRED-DEV-1](../paired-dev-1/job.json), summing the `seconds` field
over 180 sequential requests per model gives 12,554.91 seconds for the
[release](../paired-dev-1/release/replies.jsonl) and 8,591.71 for the
[adapter](../paired-dev-1/adapter/replies.jsonl). That is **3.49 and 2.39 hours** of
request time. The release ran first, so the timing difference is descriptive.

The [worker](../../paired_modal.py) recorded [21,255.01 seconds](../paired-dev-1/finished.json)
in all, or **5.90 hours**. About 108 seconds fell outside the request timers, including
input checks and model loading. The [inner timer](../paired-dev-1/progress.log) starts after
the input checks and reports 21,252 seconds. These timings describe the staged evaluation.
The clean retraining command and any future public download have separate clocks.

### What a six-question rehearsal measures

The [paired wrapper](../../reproduce.py) creates a fresh temporary directory on each
invocation when `--out` is omitted. Two offline replays of the default invocation
using archived replies and a simulated Hub each produced 180 pairs and the reported
mean credits of 0.49592 and 0.70091. A third invocation with `--smoke` produced six
pairs and mean credits of 0.42122 and 0.71788. Each invocation used a separate directory.
This checks command behavior with existing data. A public download and GPU run still
need their own timing.

For the six [rehearsal questions](../../rehearsal_audit.py), filter each linked reply
file above to the first six development item IDs at sampling seed 0. Those requests
took 479.39 seconds for the release and 268.43 for the adapter, or 12.46 minutes in
total within the original job. This subtotal excludes startup. It describes just one
set of questions at one seed and cannot supply the duration or score of the full evaluation.

## MIT Engaging

Each job used one H200 on Rex's research allocation. The seven studies below used eight jobs. The two training-seed jobs started together, so their elapsed times overlap. Times come from different clocks. The worker times omit queueing and some startup work. Keep them separate from scheduler time and from commercial credit totals.

| Study | Time recorded | Scope |
|---|---:|---|
| [24-step lists](../mit-length-1/raw/accounting.json) | 42 min 43 s | Scheduler elapsed time for 18 questions per model. GRPO lost one correct answer. |
| [Clean retraining](../mit-rehearse-1/readout.json) | 1,599 s + 215 s | Training command and six-question check, respectively. The weights and configuration matched the submitted checkpoint byte for byte. |
| [Reasoning Gym](../gym-transfer-1/raw/finished.json) | 15,474 s | Worker time for 120 release and 120 submitted-adapter replies. Both scored 95 of 100 on the primary questions. |
| [Reward assignment](../reward-transfer-1/raw/finished.json) | 15,649 s | Worker time for 120 replies per seed-2 adapter. On the same 100 primary questions, rewarding shorter correct replies saved 31.2% against shuffled rewards. |
| [Variable passes](../loop-rewrite-1/raw/run.json) | 1,090 s | Worker time for a separate pilot. All [144 replies](../loop-rewrite-1/independent_grade.json) hit the 64-token cap. The comparison was inconclusive. |
| [Explicit requests for detail](../detail-1/incomplete/accounting.tsv) | 44 min 30 s | MIT preempted the job after 22 of 44 release replies and before the adapter ran. Zero matched pairs, no grades. |
| [Training seeds](../seed-stability-1/README.md) | 1 h 7 min 15 s and 1 h 32 min 4 s | Scheduler times for two concurrent one-H200 jobs. The second included [1,964 seconds of training](../seed-stability-1/raw/replication/timing.txt) at seed 3. The three adapters used 38–40% fewer tokens on 36 fresh questions. All four models scored 36/36. |

The [release comparison](../gym-transfer-1/paired-audit.md) and the [reward comparison](../reward-transfer-1/paired-audit.md) used Reasoning Gym 0.1.25. The second changed reward assignment at a fixed training seed. The submitted checkpoint stayed at seed 0.

## Why exact scoring stayed in place

Across two state-tracking calibrations on White Circle, 224 checked synthetic messages consumed $0.56 of promotional credit. The [binding test](../wc-binding-1/README.md) accepted 17 of 32 false proposals. The [revision test](../wc-correction-1/README.md) accepted seven of 64 stale conclusions, although all 32 question-only controls reversed correctly. The 32 controls reuse concise cases. These tests rule out relying on the tested policies for training or evaluation. They say nothing about Inkling's performance. The $0.56 excludes the earlier unrelated calibration and setup.

Two later White Circle diagnostics recorded 3,904 more synthetic judgments and used an estimated $9.76 in Rex's grant credits, with zero paid usage. The [inventory pilot](../wc-inventory-1/README.md) found both policies missed 93 of 128 wrong short notes. In the [matched evidence study](../wc-state-evidence-1/README.md), supplying verified final counts reduced false flags from 50 to 10 out of 480 valid notes, while the grader missed 448 of 480 wrong notes. Both studies ended at their preregistered gates. The simulator remains the source of grades.

The [Nebius comparison](../binding-probe-1/README.md) ran 56 synthetic notes through Qwen3-30B-A3B-Instruct-2507. It passed 20 of 24 swap pairs. Its rate-based estimate was $0.0008384, not a reconciled bill. Neither service graded the competition results.
