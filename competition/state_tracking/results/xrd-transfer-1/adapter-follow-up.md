# Adapter follow-up on the 16 XRD pilot questions

On December 11, the submitted Inkling 2 Mini adapter answered the same 16 synthetic
X-ray diffraction calibration questions as the [hosted release](pilot.md). Each prompt
gave the physical rule. The model had to track the instrument calibration in effect
when each scan was taken. The 16 questions are four variants of each of four logs.

| Model | Correct | Completely correct logs | Cutoffs | Generated tokens | Mean generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hosted base, original pilot | 15/16 | 3/4 | 1 | 8,946 | 559.125 |
| GRPO adapter, local inference on Modal H200 | 16/16 | 4/4 | 0 | 4,982 | 311.375 |

The adapter used **44.31% fewer generated tokens** on these prompts. The release's only
miss was a cutoff, included in both its accuracy and token totals. Both runs used seed 0,
temperature 0.7, minimal reasoning effort and a 768-token limit. The release ran on a hosted
service on December 9. The adapter ran locally on one Modal H200. The stacks differ, so the
observed difference cannot be attributed to RL alone.

The [original design](design.md) required the release to average at most 425 tokens before
launching the 96-question comparison. The release exceeded that limit. The main study
never ran. This later, exploratory follow-up leaves the original decision in place.
It does not establish accuracy on new logs or the ability to interpret real diffraction patterns.

## Evidence

The [generator](../../xrd_panel.py) reproduced the original blind pilot file byte for byte
(SHA-256 `c608bc6dcb49039f675580a09cd97c4b495091de8b85d9276520658ba4695020`).
The regenerated answer key matched the [pilot digest](pilot.md). The
[adapter worker](../../xrd_adapter_modal.py) verified the pinned unmerged E-GRPO-1
checkpoint 71, used the original release snapshot and image, and made one request per
item. A normal stop with exactly the expected word after trimming outer whitespace
counted as correct. No adapter reply was malformed. The hosted totals come from the
collector's summary.

The worker ran revision `83dffb79704772700bc01237d2626a299a74eca2` for 958.27 seconds.
The private archive was hashed before grading. Its index SHA-256 was
`ec13619152403661d8e71c8fb81f3993b63370d0c9ca27f6724a0d60f1ce44a0`.
The adapter reply file matched the worker receipt SHA-256
`d288e659be01f05d7130787a74b88cd39ec7514838801fdc0ce67d71c3b14cf4`.
On December 12 the six archive files passed verification and rescoring reproduced
the adapter totals. Modal initially showed $1.43. Its December 12 app export showed
$1.43786127 ($1.44), with $0 billed.
