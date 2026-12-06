# The held-out comparison, frozen before it runs

Written on December 6. No held-out item has been answered by any model, and the roster's items have not been
read by either agent: only its checksum was computed. The run is made once. It waits for Eric's word.

## What is frozen

| What | Identity |
|---|---|
| Release | `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| RL adapter | `e-grpo-1/checkpoint-71`, `adapter_model.safetensors` SHA-256 `452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee` |
| Supervised adapter | `e-sft-2/checkpoint-72`, SHA-256 `0290ba7a71564ea1aa896efe51dec4cf966f6b44ec10e8cd1b0151c712329db5` |
| Compact adapter | `c1-sft-2/checkpoint-72`, SHA-256 `62b032a83c06185b588eb8e8688c44243138ec32085f6453578ec7ed16dbbd35`, added on December 6 at Eric's word, before the run |
| Adapter settings | one `adapter_config.json` for all three, SHA-256 `878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0` |
| Roster | `evaluate.py --split heldout --item-seed 0 --n-sets 10`: 60 items, SHA-256 `40d9c78867e71568f1ed0cbcaa015e6deb07cb993c577c14ac1d966ff9629433` |
| Settings | minimal effort, a limit of 768 generated tokens, temperature 0.7, sampling seed 0, one request at a time |
| Hardware | one H200 each on Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Code | the commit that adds `--expect-adapter-sha256` |

Each job enforces the freeze itself, before any model loads: `--expect-sha256` stops it if the generated roster
differs, `--expect-adapter-sha256` if the adapter's weights differ, and `--expect-adapter-config-sha256` if its
settings do, since the LoRA scaling and targets change what the same weights compute. Each run's report records
the checksums it found.

The held-out split shares no bin name and no sentence with the training or development splits, and none of
its 60 prompts equals a training or development prompt. Both adapters were chosen on development items before
this file was written, and neither is trained further.

## Readouts and what counts, fixed here

- For each model, `budgets.by_budget`: the share right, the mean credit with its interval over sets, the share
  right within each cap, cut-off replies, generated tokens, and total tokens with the prompt counted.
- Primary: `compare.py` for the RL adapter against the supervised adapter, the difference in credit on the same
  items and seed with its interval over sets, and the items each gets right that the other does not.
- Beside it, each adapter against the release in the same way.
- The compact adapter is a fourth arm on the same roster and settings. It is supervised training on text a
  program wrote, and it takes no part in the comparison of RL against supervised training. It is read against
  the release alone: its share right no more than two points under the release's, and its credit above the
  release's with an interval above zero.
- The development result is replicated in full if three things hold: the RL adapter's share right is no more
  than two points under the release's, its credit is above the supervised adapter's with an interval over sets
  above zero, and its credit is above the release's with an interval above zero. If only one of the two
  contrasts holds, that narrower result is what is reported. An interval that includes zero, and any pair
  missing from either side, is reported as such.
- Generated tokens and total tokens, with the prompt counted, are both reported for each model.
- Whatever comes out is reported. The run is not repeated, no setting is changed after it, and no other
  checkpoint is substituted.

## What it does not cover

One sampling seed and 60 items. The compact adapter that writes at every second step is not in it, since it
failed the accuracy guard on development items. Lists longer than twelve steps are not in it. The
second agent's order-log transfer set stays sealed until this run is pushed.

## Money

On Eric's Modal. From the development run's 68, 45 and 72 seconds a reply: about $6 for the release, $4 for
the RL adapter, $6 for the supervised one and $2 for the compact one, from its 24 seconds a reply. The first
three timeouts are 4,800 s, 3,200 s and 5,100 s, which is $18.16 of H200 time at Modal's rate, before the
fourth job. That is no reliable bound: CPU and memory are billed beside the GPU, and a
timeout covers one execution and not the container's start. With $81.70 metered, the run needs a few dollars
more than his $100 ceiling leaves, so it waits for the ceiling he names as well as for his word. Retries stay
off. A job that hits its timeout leaves an incomplete run, which is reported as incomplete and not repeated.
