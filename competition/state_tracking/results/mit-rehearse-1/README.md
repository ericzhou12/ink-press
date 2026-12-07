# A clean retrain reproduced checkpoint 71 byte for byte

On December 7, a single H200 on MIT Engaging ran the [training script](../../train.sh)
from a clean archive of `485bce1e`. The unmodified command took **1,599 seconds
(26 minutes 39 seconds)**, including row construction, tokenizer checks, training,
validation and saving. The image and public model were cached. This excludes
queueing, asset verification, container startup and the subsequent 215-second
check of the checkpoint and six replies.

```bash
bash competition/state_tracking/train.sh /research/output/run
```

The [training and validation digests](raw/rows.sha256) matched the original
[pool](../pool-st-1/manifest.json). The saved [adapter and configuration](raw/checkpoint.json)
matched the [original checkpoint digests](../weight-edit-1/edits.json) after 71
optimizer steps. We checked all three saved file hashes against the remote
files. No checkpoint was committed.

The [first six questions](inputs.jsonl) from DEV-EVAL-1 cover a single set
at six depths. Both this retrain and the original Modal adapter answered 6/6
correctly with 1,300 generated tokens in total. At sampling seed zero, minimal
effort, temperature 0.7 and a 768-token cap, all six records were identical
except for elapsed time. This checks reproducibility on two H200 environments.
It adds no independent accuracy evidence and does not guarantee identical
sampling for other inputs or hardware.

[Job 32091484](raw/accounting.json) ran the pinned Halo Hopper 1.3.0 image
through Apptainer. The scheduler record was unavailable at collection.
The job had left the queue, and the worker wrote its [completion checksums](raw/finished.sha256)
after all six replies. All four files verified. The log included temporary
NFS file cleanup errors. No request failed. Evidence was pushed at `705c1b59`
before grading. Reproduce the [comparison](readout.json) from the private root.

```bash
D=competition/state_tracking/results/mit-rehearse-1
PYTHONPATH=. python "$D/verify.py" | cmp - "$D/readout.json"
```
