# Where the two trained adapters differ

Exploratory, December 7. The question is whether a small change to the GRPO adapter
could shorten correct responses further. No edited checkpoint was created or evaluated.
The candidate remains E-GRPO-1, checkpoint 71.

## What the checkpoints show

Both adapters have rank 16 and alpha 32 with the same configuration hash in the
[checkpoint record](../heldout-1/manifest.json). We compared their effective updates
`2 B A` layer by layer. This removes the ambiguity of comparing individual factors, which
can be rescaled without changing the product. Each physical matrix counts once, regardless
of [how many times it runs](../../../role_conflict/results/varloop-read-1/config-preflight.md).
Cosine here is the inner product divided by the product of the norms after concatenating
all matrices in the row.

| Attention output projections | GRPO vs supervised cosine | Layers with negative inner product | Share of total squared GRPO update norm |
|---|---:|---:|---:|
| Before the loop, 0–5 | +0.0537 | 1/6 | 5.12% |
| In the loop, 6–17 | −0.0200 | 6/12 | 21.45% |
| After the loop, 18–23 | −0.2433 | 6/6 | 12.65% |

Across all 120 matrices the cosine is +0.0094. All six late value projections also have
negative inner products (pooled cosine −0.1395). The pattern therefore does not uniquely
identify the output projections. The runs differ in objective, learning rate and examples
per step. Neither the location nor the sign establishes a mechanism for brevity.

## What would distinguish a targeted edit from changing strength?

One exploratory contrast would multiply only the six late output-projection updates by
1.25 on a copy. Uniformly multiplying all adapter updates by
`1 + 0.25 × sqrt(0.12647412472545824)`, about 1.08891, matches the Frobenius distance
from the original adapter before rounding. The distance controls for edit size. It does
not guarantee equal changes to activations. The original GRPO model is a necessary
third arm. These are proposed controls, with no outcome data.

## Reproduce

The [read-only script](inspect_updates.py) checks the two previously registered file hashes
before decoding the BF16 factors with NumPy. Pass the GRPO and supervised weight files in
that order. It prints all five projection types for every layer group.

```bash
python competition/state_tracking/results/adapter-geometry/inspect_updates.py \
  /path/to/e-grpo-1/checkpoint-71/adapter_model.safetensors \
  /path/to/e-sft-2/checkpoint-72/adapter_model.safetensors
```
