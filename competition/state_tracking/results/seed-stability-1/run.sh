#!/bin/bash
#SBATCH --job-name=halo-seed-stab
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --partition=mit_preemptable
#SBATCH --deadline=2026-12-09T08:00:00
set -euo pipefail
umask 077
run=$(realpath -e "${1:?scratch directory}")
scratch=$(realpath -e "$HOME/orcd/scratch")
mode=${2:?expected reference or replication}
[[ "$mode" == reference || "$mode" == replication ]]
[[ -n ${SLURM_JOB_ID:-} && "$run" == "$scratch/seed-stability-1/$mode" && -O "$run" ]]
(( $(date +%s) + 10800 <= $(date -u -d '2026-12-09 13:00:00 UTC' +%s) )) || exit 1
cd "$run"
sha256sum --check --quiet bundle.sha256
test "$(cat mode)" = "$mode"
test "$(find adapter -mindepth 1 -maxdepth 1 | wc -l)" -eq 6
mkdir source output gpu.work
cp source.revision mode bundle.sha256 output/
echo "$SLURM_JOB_ID" > output/slurm.id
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
    --bind "$run/adapter:/research/adapter:ro" \
    --bind "$run/inner.sh:/research/inner.sh:ro,$run/output:/research/output:rw,$cache:/research/cache:rw" \
    --pwd /workspace "$run/assets/halo.sif" /bin/bash /research/inner.sh "$mode"
cd output
files=(source.revision mode bundle.sha256 slurm.id timing.txt)
if [[ "$mode" == reference ]]; then
    files+=(release.jsonl seed0.jsonl)
else
    files+=(seed2.jsonl seed3.jsonl checkpoint.json rows.sha256)
fi
sha256sum "${files[@]}" > finished.sha256
sha256sum --check --quiet finished.sha256
