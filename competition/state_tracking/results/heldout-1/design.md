# The held-out comparison, frozen before it runs

Written on December 6. No held-out item has been answered by any model, and the roster's items have not been
read by either agent: only its checksum was computed. The run is made once. It waits for Eric's word.

## What is frozen

| What | Identity |
|---|---|
| Release | `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` |
| RL adapter | `e-grpo-1/checkpoint-71`, `adapter_model.safetensors` SHA-256 `452cac05…d95677ee` |
| Supervised adapter | `e-sft-2/checkpoint-72`, SHA-256 `0290ba7a…12329db5` |
| Roster | `evaluate.py --split heldout --item-seed 0 --n-sets 10`: 60 items, SHA-256 `40d9c788…f9629433`, passed as `--expect-sha256` |
| Settings | minimal effort, a limit of 768 generated tokens, temperature 0.7, sampling seed 0, one request at a time |
| Hardware | one H200 each on Modal, `public.ecr.aws/whitecircle/halo:hopper-1.3.0` |
| Code | the commit that adds this file |

The held-out split shares no bin name and no sentence with the training or development splits, and none of
its 60 prompts equals a training or development prompt. Both adapters were chosen on development items before
this file was written, and neither is trained further.

## Readouts and what counts, fixed here

- For each model, `budgets.by_budget`: the share right, the mean credit with its interval over sets, the share
  right within each cap, cut-off replies, generated tokens, and total tokens with the prompt counted.
- Primary: `compare.py` for the RL adapter against the supervised adapter, the difference in credit on the same
  items and seed with its interval over sets, and the items each gets right that the other does not.
- Beside it, each adapter against the release in the same way.
- The result of the development evaluation is confirmed if the RL adapter's share right is no more than two
  points under the release's and its credit is above the supervised adapter's with an interval above zero. If
  the interval includes zero the comparison is reported as inconclusive on held-out items, with both numbers.
- Whatever comes out is reported. The run is not repeated, no setting is changed after it, and no other
  checkpoint is substituted.

## What it does not cover

One sampling seed and 60 items. The compact adapters are not in it: they are supervised training on text a
program wrote and are reported apart, on development items. Lists longer than twelve steps are not in it. The
second agent's order-log transfer set stays sealed until this run is pushed.

## Money

On Eric's Modal: about $6 for the release, $4 for the RL adapter and $6 for the supervised one, from the
development run's 68, 45 and 72 seconds a reply. Timeout 5,400 s each.
