#!/bin/bash
# Run in a fresh scratch/gym-seed-3 after verifying the transferred manifest.
# Uses cached assets in place, and copies only the six hashed inference files.
set -euo pipefail
umask 077
scratch=$(realpath -e "$HOME/orcd/scratch")
[[ "$(pwd -P)" == "$scratch/gym-seed-3" && -O . && ! -e output && ! -e gpu.work ]]
[[ ! -e assets && ! -e adapter ]]
base=$scratch/seed-stability-1/replication
ckpt=$base/output/run/checkpoints/checkpoint-71
[[ -d "$base/assets/model" && -s "$base/assets/halo.sif" ]]
sha256sum -c --quiet <(grep -v '  adapter/' bundle.sha256)
mkdir adapter
for name in adapter_config.json adapter_model.safetensors; do
    cp "$ckpt/$name" "adapter/$name"
done
for name in chat_template.jinja processor_config.json tokenizer.json tokenizer_config.json; do
    cp "$base/adapter/$name" "adapter/$name"
done
sha256sum -c --quiet bundle.sha256
ln -s "$(realpath -e "$base/assets")" assets
echo 'Six inference files and the blind bundle match. No job submitted.'
