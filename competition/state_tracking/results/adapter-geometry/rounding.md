# Why we evaluate the adapter separately

We checked whether folding the learned update into the original weights and
saving them in bfloat16 would preserve the update. In two disjoint samples,
**76–77% of nonzero scalar changes rounded back to the original weight**.
Small changes are particularly easy to lose. The fraction is a count of
entries and says nothing directly about accuracy or the fraction of learning lost.

The [evaluated loader](../../../role_conflict/local_model.py) keeps the adapter
separate. Continue to use that path for reproduction. The calculation below
does not run a merge tool, an inference engine or a benchmark.

| Sample and storage | Nonzero scalar changes | Rounded away | Relative error in update | Cosine with intended update |
|---|---:|---:|---:|---:|
| [First, BF16](rounding.json) | 3,704,832 | 2,849,164 (76.90%) | 0.7234 | 0.7150 |
| [Disjoint check, BF16](rounding-check.json) | 3,704,831 | 2,823,543 (76.21%) | 0.7243 | 0.7145 |
| Same check, FP32 | 3,704,831 | 105 (0.0028%) | 0.000023 | >0.999999 |

## Why a change in direction matters

A large count of lost entries alone could just mean many tiny changes disappeared.
We also compared the vectors of changes. For the original base weights W, the
intended change D is 2BA from the saved rank-16 factors. The simulated change R
is BF16(FP32(W + D)) − W. We compute BA in double precision. The relative
error above is ‖R − D‖ / ‖D‖ over the sampled entries. The FP32 control omits
the final BF16 cast.

Even a scalar chosen after rounding to minimize ‖aR − D‖ cannot undo a change in
direction. Its smallest possible relative error is √(1 − cosine²), about 0.70
in both BF16 samples. This calculation concerns rescaling R after the cast.
Scaling the adapter before rounding is a different intervention.

## What we measured

On December 9 we read one of 128 equal blocks of contiguous output rows from
each of the 120 targeted matrices in the [pinned base](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9).
The first byte of SHA-256 of the original tensor name, modulo 128, selects the
block. The follow-up shifts the block by 64 modulo 128. Each sample covers
1/128 of these matrices by entry count, weighting physical weights once even
when layers repeat. We used the [Transformers 5.24.1 names](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/conversion_mapping.py)
for the five attention projections and checked all shapes against the adapter.

This is an exploratory sample of one checkpoint. Adjacent rows can be correlated.
The follow-up uses the same trained model. It also checks the NumPy calculation
against PyTorch's native BF16 cast at every sampled entry. Neither computation
models rounding during inference, dequantization of other layers, or all
intermediate operations of an actual export. A comparison of generated replies
would be needed to measure a behavioral difference.

## Reproduce

The [probe](../../rounding_probe.py) checks the local adapter and configuration
hashes, then reads the public shard header and about 7.4 MB of row data per
invocation. It checks each byte range and records a digest of the sampled bytes.
It does not download or verify the entire shard. No local weights are transmitted.
The second invocation additionally needs PyTorch. We used NumPy 2.3.5 and
PyTorch 2.15.0 on CPU. Compare digests and counts first, then floating point
results within numerical tolerance.

```sh
python -B -m competition.state_tracking.rounding_probe CHECKPOINT
python -B -m competition.state_tracking.rounding_probe CHECKPOINT --cross-check
```
