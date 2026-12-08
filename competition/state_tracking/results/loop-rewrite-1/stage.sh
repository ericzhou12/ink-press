#!/bin/bash
#SBATCH --job-name=halo-loop-assets
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
cd "$(realpath -e "$HOME/orcd/scratch/loop-rewrite-1-assets")"
[[ -O . && -n ${SLURM_JOB_ID:-} && ! -e verified ]]
rev=422ff4f8301c1e26ffbc3ec999a16f4bb450e78c
snapshot="models--thinkingmachines--TML-d24-varloop-research/snapshots/$rev"
mkdir -p "$snapshot"
for f in chat_template.jinja generation_config.json hf_quant_config.json model.safetensors.index.json processor_config.json special_tokens_map.json tokenizer_config.json config.json tokenizer.json model-00001-of-00001.safetensors; do
    echo "Fetching $f"
    curl -q -fsSL --connect-timeout 15 --max-time 2200 "https://huggingface.co/thinkingmachines/TML-d24-varloop-research/resolve/$rev/$f" -o "$snapshot/$f"
done
python3 -B - "$snapshot" <<'PY'
import sys, hashlib
from pathlib import Path
if not hasattr(hashlib, 'file_digest'):
    def digest(f, name):
        h = hashlib.new(name)
        for part in iter(lambda: f.read(8388608), b''):
            h.update(part)
        return h
    hashlib.file_digest = digest
from varloop_collect import verify_snapshot
verify_snapshot(Path(sys.argv[1]))
PY
touch verified
echo "Pinned assets verified"
