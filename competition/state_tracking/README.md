# How few tokens does Inkling 2 Mini need to track state?

A Halo Competition post-training study on `thinkingmachines/Inkling-2-Mini` (track `ft-inkling`), beside the
source-selection project in `competition/role_conflict`.

The release tracks twelve updates to four bins almost without error when it writes each step out, at about 380
generated tokens an answer. We trained it with Halo to write less and stay right. On 60 development items an
adapter trained by offline GRPO on the model's own sampled replies answers in 226 tokens with 59 right, against
384 tokens and 58 right for the release, and ahead of supervised training on the same replies. No held-out item
has been scored yet. [proposal.md](proposal.md) has the findings, the published work the design follows and
what is still open; [design.md](design.md) defines the task.

Run every command from the root of the checkout. The generator, the scorers and the tests need only the Python
standard library. Collecting replies needs an OpenAI-compatible endpoint, and training and `evaluate.py` need
the Halo image on one GPU.

## What each file owns

| File | What it owns |
|---|---|
| `machine.py` | the six operations, a list's result, and the steps an answer depends on |
| `generator.py` | items by split, seed and size; chain items in which every step matters |
| `readout.py` | exact grading, the share right by depth and by length |
| `budgets.py` | the efficiency score: the credit of a right reply for the token budgets it fits in |
| `prompt_baseline.py` | the comparison that costs no training, one sentence added to the system message |
| `pool.py` | sampled replies as offline-GRPO groups or supervised rows, with one validation split |
| `traces.py` | compact scratchpads written by the interpreter, for the supervised compact adapters |
| `reply_labels.py` | labels that train a supervised row's reasoning as well as its answer |
| `evaluate.py` | the one evaluation command: generate items, answer them in the Halo image, report |
| `compare.py` | two finished evaluations compared on the same items and seeds |
| `modal_app.py` | Modal entry points for the dataset check, training and evaluation |
| `order_transfer.py` | the second agent's order-log transfer set, with its held-out roster sealed |

## Reproduce

```bash
# items: 50 training sets of six depths each
python -m competition.state_tracking.generator --split train --n-sets 50 --out train_items.jsonl

# eight reasoned replies to each from the release (results/pool-st-1/design.md has the settings)
python -m competition.role_conflict.replies --items train_items.jsonl --out replies.jsonl \
    --seeds 0 1 2 3 4 5 6 7 --retry-rate-limits-only --base-url https://openrouter.ai/api/v1 \
    --model thinkingmachines/inkling-2-mini --max-tokens 1536 --temperature 0.7 \
    --extra-body '{"reasoning_effort": "minimal", "provider": {"order": ["primeintellect/fp4"], "allow_fallbacks": false}}'

# rows for both arms, the last three sets held out for validation
python -m competition.state_tracking.pool --items train_items.jsonl \
    --source plain train_items.jsonl replies.jsonl --out grpo_rows.jsonl --validation-sets 3
python -m competition.state_tracking.pool --items train_items.jsonl \
    --source plain train_items.jsonl replies.jsonl --out sft_rows.jsonl --validation-sets 3 --supervised

# train (the two YAML files hold the direct Halo commands), then score and compare
modal run -m competition.state_tracking.modal_app::dataset --rows grpo_rows.jsonl --name pool1_grpo
modal run -m competition.state_tracking.modal_app::train --dataset pool1_grpo --run e-grpo-1
python -m competition.state_tracking.evaluate --split dev --out OUT/release --seeds 0
python -m competition.state_tracking.evaluate --split dev --out OUT/e-grpo-1 --seeds 0 --adapter ADAPTER_DIR
python -m competition.state_tracking.compare --first OUT/release --second OUT/e-grpo-1
```

`evaluate.py` takes about a minute a reply for the release on one H200, so its default of 60 items and three
seeds is about three and a half hours. `--n-sets 1 --seeds 0` is six items.

## Results

Each folder under `results/` holds a design written before its run, the raw replies pushed before they were
graded, a manifest with checksums, and a readout.

| Folder | What it holds |
|---|---|
| `probe-st-1`, `probe-st-2` | the untrained release: direct answers against reasoning, the spread of reply lengths, direct answers on chains of 1 to 12 steps, and reasoning at 24 and 48 steps |
| `smoke-st-1` | ten steps of the offline GRPO recipe, to learn that it runs on this model |
| `pool-st-1` | the training pool and the rows built from it |
| `e-grpo-1`, `e-sft-2`, `compact-st-1` | the training runs |
| `dev-eval-1` | five models on one development roster, and the release at a lower effort |
| `heldout-1` | the frozen design of the held-out comparison, not yet run |

The 100 general controls for these adapters are in `competition/role_conflict/results/general-controls-1`.

```bash
python -m pytest competition/state_tracking -q
```
