#!/bin/bash
#SBATCH --job-name=halo-rehearse1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
run=$(realpath -e "${1:?scratch directory}")
scratch=$(realpath -e "$HOME/orcd/scratch")
[[ -n ${SLURM_JOB_ID:-} && "$run" == "$scratch/mit-rehearse-1" && -O "$run" ]]
cd "$run"
sha256sum --check --quiet bundle.sha256
mkdir source output gpu.work
python3 verify_assets.py
tar -xzf source.tar.gz -C source
cache=$run/gpu.work/cache
rev=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
repo=$cache/hf/hub/models--thinkingmachines--Inkling-2-Mini
mkdir -p gpu.work/{host-home,tmp} "$repo/refs" "$repo/snapshots" "$cache/tmp"
printf '%s' "$rev" > "$repo/refs/main"
ln -s /research/model "$repo/snapshots/$rev"
apptainer=/orcd/software/core/001/pkg/apptainer/1.4.2/bin/apptainer
echo "Slurm $SLURM_JOB_ID source $(cat source.revision)"
env -i HOME="$run/gpu.work/host-home" PATH=/usr/bin:/bin LANG=C \
    TMPDIR="$run/gpu.work/tmp" APPTAINER_TMPDIR="$run/gpu.work/tmp" \
    APPTAINER_CACHEDIR="$cache" APPTAINER_CONFIGDIR="$run/gpu.work/host-home/.apptainer" \
    APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?No GPU allocated}" \
    APPTAINERENV_PYTHONPATH=/workspace APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 \
    APPTAINERENV_HOME=/research/cache APPTAINERENV_XDG_CACHE_HOME=/research/cache/xdg \
    APPTAINERENV_HF_HOME=/research/cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 \
    APPTAINERENV_HF_HUB_CACHE=/research/cache/hf/hub APPTAINERENV_HF_DATASETS_CACHE=/research/cache/hf/datasets \
    APPTAINERENV_TRANSFORMERS_OFFLINE=1 APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 \
    APPTAINERENV_TRITON_CACHE_DIR=/research/cache/triton APPTAINERENV_TMPDIR=/research/cache/tmp \
    APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/research/cache/inductor APPTAINERENV_OMP_NUM_THREADS=4 \
    APPTAINERENV_PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    APPTAINERENV_HALO_DATA_ROOT=/research/output APPTAINERENV_HALO_IN_CONTAINER=1 \
    "$apptainer" exec --nv --containall --cleanenv --no-mount home,cwd,hostfs,bind-paths \
    --bind "$run/source:/workspace:ro,$run/inputs.jsonl:/research/inputs.jsonl:ro,$run/assets/model:/research/model:ro" \
    --bind "$run/inner.sh:/research/inner.sh:ro,$run/output:/research/output:rw,$cache:/research/cache:rw" \
    --pwd /workspace "$run/assets/halo.sif" /bin/bash /research/inner.sh
cd output
sha256sum replies.jsonl checkpoint.json timing.txt rows.sha256 > finished.sha256
