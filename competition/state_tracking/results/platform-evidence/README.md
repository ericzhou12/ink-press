# Evidence behind the platform totals

Private reporting ledger as of December 7 ET. The study meters below belong to Rex only. Eric's training and evaluation usage is separate. These figures describe resources used to test the claims, not the cost of training the submitted adapter.

| Rex's Modal work | Metered USD | What it established |
|---|---:|---|
| [Paired development](../paired-dev-1/README.md) | 31.36 | 360 replies reproduced across job layouts on text, reasoning, finish reason and both token counts. Generated token IDs were not compared. Count the sample once. |
| [Reward assignment](../rank-direction-1/README.md) | 30.71 | Same pool and reward multisets. Favoring short, shuffled or long correct replies produced means of 222, 393 and 594 tokens. One shuffle and one training seed. |
| [Weight editing](../weight-edit-1/README.md) | 12.21 | The targeted change failed its screen. The submitted adapter stays at original strength. |
| [Held-out comparison](../heldout-1/README.md) | 19.29 | Three scored jobs, including two timeouts. Across all 60 questions, worst-case mean credit gains for RL are +0.1599 over release and +0.1421 over supervised, rounded. These bounds concern missing replies, not sampling uncertainty. |

The four rows above total **$93.57** after adding the unrounded app costs and rounding once. The held-out row sums the release, GRPO and SFT meters ($7.09329005, $4.77214735 and $7.42627093). The separate heldout-model app is excluded. Interrupted pilots, setup and other usage are outside this subtotal. The workspace billing summary showed $97.38 of application credits applied and $0 billed before the new run. The per-app hourly export and monthly summary can differ. Do not assign the difference to a study or add the subtotal to the workspace total.

[GYM-SFT-1](../gym-sft-1/launch.md) separately used $16.51 of the $25 reservation. It finished all 120 requests with $0 billed to the workspace. It adds only the existing supervised adapter. Report GRPO and SFT together on 100 primary questions, with the other 20 separate, including null outcomes, accuracy tradeoffs or incomplete collection. Distinguish this recipe comparison from [REWARD-TRANSFER-1](../reward-transfer-1/design.md), which changes reward assignment under the same training recipe. The [original Gym readout](../gym-transfer-1/paired-audit.md) used Reasoning Gym 0.1.25 and ran on MIT.

## Why exact scoring stayed in place

Across two state-tracking calibrations on White Circle, 224 checked synthetic messages consumed $0.56 of promotional credit. The [binding test](../wc-binding-1/README.md) accepted 17 of 32 false proposals. The [revision test](../wc-correction-1/README.md) accepted seven of 64 stale conclusions, although all 32 question-only controls reversed correctly. The 32 controls reuse concise cases. These tests rule out relying on the tested policies for training or evaluation. They say nothing about Inkling's performance. The $0.56 excludes the earlier unrelated calibration and setup.

The [Nebius comparison](../binding-probe-1/README.md) ran 56 synthetic notes through Qwen3-30B-A3B-Instruct-2507. It passed 20 of 24 swap pairs. Its rate-based estimate was $0.0008384, not a reconciled bill. Neither service graded the competition results.
