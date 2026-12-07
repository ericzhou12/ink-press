# CRUX-O-1 • Does the token saving transfer to predicting code outputs?

Registered on December 6, 2026 Eastern, before model calls. The scope is a zero-shot pilot on
a fixed subset of [CRUXEval-O](https://github.com/facebookresearch/cruxeval). The prompts, subset
and strict literal grader differ from the official harness. These scores cannot be ranked against
the full benchmark. Public examples may have appeared in pretraining.

## Freeze

Use the [pinned file](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl)
from Gu et al., [CRUXEval](https://proceedings.mlr.press/v235/gu24c.html), under the repository's
[MIT license](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/LICENSE).
Rank the 800 IDs by SHA-256 of `crux-o-1/` followed by the ID. Take the first 32 in that order,
without filtering by difficulty or output type. [selection.jsonl](selection.jsonl) records the
IDs and message hashes. Only the requests reach the GPU. Treat code and answers as data. Neither
is run. The reference outputs stay local until grading.

| SHA-256 | File |
|---|---|
| `8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96` | Source |
| `e22c379f05f8e31c792888977cb10a80a4ada843323f645a410e88c956341919` | inputs.jsonl |
| `850e40cfc7ea11d19a184b27a846e0052bb028ba1fc371f8beb5d2e5dce18404` | key.jsonl |
| `b3cea95738a092c60c243077f780f73a60aaf7b56f8d89015a32f0ca9d5149ca` | selection.jsonl |

Same [frozen models](../heldout-1/manifest.json) as the inventory comparison. Use the released
Inkling 2 Mini at fcd43a42, e-grpo-1 checkpoint 71 and e-sft-2 checkpoint 72. The runner checks
each adapter and its configuration before loading. Give each the same 32 questions once at seed 0,
temperature 0.7, minimal effort, 768 generated tokens, native three passes, one request at a time.
Use the Halo Hopper 1.3.0 image on one H200 per arm.

## Decision rule

The primary difference is RL minus the release in mean efficiency credit on the same items.
A correct, normally stopped Python literal earns one minus generated tokens divided by 768.
Compare types and values recursively, ignoring dictionary order. An incorrect value, a format
error or a cutoff gets zero. Report these separately. Missing or failed calls are unknown.
Report coverage, full-roster worst and best cases, paired accuracy, mean generated and total
tokens, and lengths on the subset both models got right. Resample whole questions 2,000 times
with seed 0 for paired 95% bootstrap intervals. Show the same comparisons with supervised training.

Call this a promising transfer signal only with complete RL and release coverage, at most one
fewer correct answer for RL out of 32, at least 20% fewer generated tokens on average and a
paired credit interval entirely above zero. Apply the same rule separately against supervised
training before claiming an advantage over that recipe. A pass does not establish equivalent
accuracy. A miss limits the claim to the evidence we have. Do not select another subset or
model in response. This pilot cannot show whether RL generally reduces the work of reasoning.

## Cost and recovery

Rex's separate Modal grant only. The planning ceiling is $25 for all three arms together.
At $4.99 per H200 hour, $0.04730 per CPU hour and $0.008 per GiB hour, three concurrent workers
at four CPUs and up to 64 GiB each for 4,500 seconds plus 300 seconds of startup each project to
$22.77 at those limits. This estimate excludes service overhead and is not a provider billing cap.
Allow one container per arm, zero retries, and a shutdown margin to preserve partial files.
Save the original replies with checksums on the private branch before grading. Report incomplete
coverage without filling gaps. Keep the earlier inventory evaluation and order roster closed.

## Reproduce

Run from the repository root. The collection command costs credits and requires the cached model and
checkpoints. The first and last commands only prepare or score local files.

```sh
python -m competition.state_tracking.crux_data --source cruxeval.jsonl --out DIR
# Once per ARM in release, grpo, sft on a fresh volume with the frozen checkpoints
modal run --detach -m competition.state_tracking.crux_modal::run --arm ARM --inputs DIR/inputs.jsonl
# After retrieving each arm's replies from /state_tracking/evals/crux-o-1-ARM/
python -m competition.state_tracking.crux_score --key DIR/key.jsonl \
    --release release/replies.jsonl --grpo grpo/replies.jsonl --sft sft/replies.jsonl
```
