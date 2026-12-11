# Adapter follow-up on the 16 XRD pilot questions

On December 11, the unmerged checkpoint-71 GRPO adapter answered all 16 original synthetic X-ray diffraction calibration questions correctly. It averaged 311.375 generated tokens, 44.31% fewer than the hosted base model's 559.125. The baseline was collected by Eric's side on December 9. The models used the same prompts, seed, temperature, reasoning-effort setting and token cap. The hosted base and the adapter on one Modal H200 used different inference stacks. The comparison is descriptive. Four synthetic logs do not establish accuracy noninferiority or real-world diffraction performance.

| Model | Correct | Completely correct logs | Cutoffs | Generated tokens | Mean generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hosted base, original pilot | 15/16 | 3/4 | 1 | 8,946 | 559.125 |
| GRPO adapter, local inference on Modal H200 | 16/16 | 4/4 | 0 | 4,982 | 311.375 |

The saved blind pilot roster reproduced a byte-for-byte match, with SHA-256 `c608bc6dcb49039f675580a09cd97c4b495091de8b85d9276520658ba4695020`. The regenerated key matched the previously fixed digest. The worker verified the pinned unmerged checkpoint, used the release snapshot and image specified in the original design, and made one request per item at seed 0, temperature 0.7, minimal reasoning effort, and a 768-token cap. A normal stop with exactly the expected word, ignoring leading and trailing whitespace, counted as correct. The adapter made no malformed replies.

The worker ran revision `83dffb79704772700bc01237d2626a299a74eca2` for 958.27 seconds and stopped. The private archive was hashed before grading (index SHA-256 `ec13619152403661d8e71c8fb81f3993b63370d0c9ca27f6724a0d60f1ce44a0`). The adapter reply file matched the worker receipt SHA-256 `d288e659be01f05d7130787a74b88cd39ec7514838801fdc0ce67d71c3b14cf4`. Modal metered $1.43 and reported $0 billed. The 96-question main comparison remains closed, and this follow-up is separate from the competition entry.
