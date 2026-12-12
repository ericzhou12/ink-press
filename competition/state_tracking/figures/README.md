# Figures

Drawn by `python -B -m competition.state_tracking.figure_gallery OUT` from the result files. Blue is the
base model, orange the RL adapter and green an SFT adapter in every figure.

| File | Shows | Read from |
|---|---|---|
| `01-headline.png` | Shorter replies on every attempt | `paired-dev-1/audit.json` |
| `02-tokens-by-question.png` | Shorter replies on every question | `paired-dev-1 replies` |
| `03-right-within-tokens.png` | Right answers within a token budget | `paired-dev-1 replies` |
| `04-right-within-seconds.png` | Right answers within a time budget | `paired-dev-1 replies` |
| `05-tokens-by-depth.png` | The saving holds at every depth | `paired-dev-1/route-depth.json` |
| `06-credit-by-sampling-seed.png` | The lead holds at each sampling seed | `paired-dev-1/audit.json` |
| `07-held-out.png` | Held-out questions | `heldout-1/readout.json` |
| `08-without-training.png` | Lower reasoning effort does not give the saving | `effort-screen-2/readout.json` |
| `09-reward-assignment.png` | The assignment of rewards sets the length | `rank-direction-1/readout.json` |
| `10-reward-assignment-off-task.png` | The same holds off the task, on Reasoning Gym | `reward-transfer-1/readout.json` |
| `11-training-seeds.png` | Three training seeds give a similar saving | `seed-stability-1/readout.json` |
| `12-training-seeds-by-set.png` | The saving on each set of new questions | `seed-stability-1/readout.json` |
| `13-tokens-saved-every-test.png` | Fewer generated tokens on every test | `the readouts of each test` |
| `14-right-answers-every-test.png` | Right answers on every test | `the readouts of each test` |
| `15-off-task-tokens.png` | Off the trained task | `gym-transfer-1, gym-sft-1, crux-o-2, math-guard-1` |
| `16-reasoning-gym-by-task.png` | Reasoning Gym task by task | `gym-transfer-1/readout.json` |
| `17-errors-a-caller-can-see.png` | Errors a caller can and cannot see | `gym-transfer-1, gym-sft-1` |
| `18-lists-of-24-steps.png` | Lists of 24 steps, twice the trained length | `mit-length-1/readout.json` |
| `19-sum-of-two-bins.png` | Sum of two bins | `two-sources-1/independent_recount.json` |
| `20-ifeval-outcomes.png` | IFEval: prompts with every instruction met | `ifeval-1/readout.json` |
| `21-ifeval-by-instruction.png` | IFEval: single instructions by kind | `ifeval-1/readout.json` |
| `22-answering-without-writing.png` | Answering without writing the steps | `silent-rl-1/readout.json` |
| `23-written-steps.png` | Steps whose updated count is written | `written-updates/readout.json` |
| `24-right-within-256-tokens.png` | Right within 256 tokens, beside SFT adapters | `dev-budget-frontier/summary.json` |
| `25-new-arithmetic.png` | Arithmetic the training never showed | `arithmetic-transfer/readout.json` |
| `26-merging-in-bf16.png` | A BF16 merge rounds most of the update away | `adapter-geometry/rounding.json, rounding-check.json` |
| `27-reproduction-time.png` | Time of the reproduction run | `cold-run/cold-run-1` |
| `28-draft-instruction.png` | One sentence asking for a short draft does not help | `probe-st-2/readout.json` |
| `29-where-the-saving-is.png` | The saving is in the text of the steps | `rank-direction-1 (numbers sheet, claim 7)` |
| `30-scaling-the-update.png` | Scaling the RL adapter's update scales the saving | `weight-edit-1/readout.json` |
| `31-asking-about-any-bin.png` | Asking about a bin listed later | `query-switch-1/measurements.jsonl` |
| `32-direct-answers.png` | The base model answering without writing its steps | `probe-st-2/readout.json` |
