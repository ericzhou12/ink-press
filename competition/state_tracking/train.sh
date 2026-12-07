#!/usr/bin/env bash
# Retrain the adapter from a clean checkout, in the Halo image on one GPU: build the training rows from the saved
# pool, check their rendered lengths, write the dataset Halo reads and run the offline GRPO recipe on it.
#
#   bash competition/state_tracking/train.sh OUT [--key=value flags for scripts/training/grpo/offline.py]
#
# OUT/data holds the rows and the dataset, OUT/checkpoints the adapter. The recipe file is read and not changed:
# its dataset line is filled into a copy.
set -euo pipefail

OUT=${1:?usage: bash competition/state_tracking/train.sh OUT [--key=value flags]}
shift
HERE=competition/state_tracking
POOL=$HERE/results/pool-st-1
RECIPE=$HERE/inkling2-mini-offline-grpo-lora.yaml
MODEL=$(sed -n 's/^model_name_or_path: *//p' "$RECIPE")
REVISION=$(sed -n 's/^model_revision: *//p' "$RECIPE")
DATA=$OUT/data
mkdir -p "$DATA"

python -m competition.state_tracking.pool --items "$POOL/train_items.jsonl" \
    --source plain "$POOL/train_items.jsonl" "$POOL/replies.jsonl" \
    --out "$DATA/grpo_rows.jsonl" --validation-sets 3

for rows in "$DATA/grpo_rows.jsonl" "$DATA/grpo_rows.jsonl.validation"; do
    python competition/role_conflict/preflight.py --dataset "$rows" --model "$MODEL" --revision "$REVISION" \
        --max-prompt-length 512 --max-completion-length 1536
done

python -c "import datasets as d, sys; d.DatasetDict(train=d.Dataset.from_json(sys.argv[1]), test=d.Dataset.from_json(sys.argv[2])).save_to_disk(sys.argv[3])" \
    "$DATA/grpo_rows.jsonl" "$DATA/grpo_rows.jsonl.validation" "$DATA/grpo_rows"

grep -q "path/to/grpo_rows" "$RECIPE" || { echo "the recipe no longer holds the dataset placeholder" >&2; exit 1; }
sed "s|path/to/grpo_rows|$DATA/grpo_rows|" "$RECIPE" > "$DATA/recipe.yaml"

python scripts/training/grpo/offline.py "$DATA/recipe.yaml" --output_dir="$OUT/checkpoints" --report_to=none "$@"
