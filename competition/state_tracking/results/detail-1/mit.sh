#!/bin/bash
#SBATCH --job-name=halo-detail1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=04:20:00
#SBATCH --no-requeue
#SBATCH --partition=mit_preemptable
#SBATCH --deadline=2026-12-09T08:00:00
set -euo pipefail
umask 077

# Refuse a late start even if the scheduler deadline was overridden.
(( $(date +%s) + 15600 <= $(date -u -d '2026-12-09 13:00:00 UTC' +%s) )) || exit 1
run=$(realpath -e "${1:?supply the absolute scratch run directory}")
scratch=$(realpath -e "$HOME/orcd/scratch")
[[ -n ${SLURM_JOB_ID:-} && "$run" == "$scratch/detail-1" && -O "$run" ]]
cd "$run"
[[ -s assets/halo.sif && -s assets/model-manifest.json && -s assets/halo.sif.sha256 ]]
[[ -s code/competition/role_conflict/replies.py && -s code/competition/state_tracking/results/detail-1/inputs.jsonl && ! -e output && ! -e gpu.work ]]
sha256sum --check --quiet bundle.sha256
[[ $(find adapter -mindepth 1 -maxdepth 1 | wc -l) -eq 6 ]]
revision=$(cat source.revision)
[[ $revision =~ ^[0-9a-f]{40}$ ]]
model=/mnt/halo/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
adapter=/mnt/halo/state_tracking/checkpoints/e-grpo-1/checkpoint-71
python3 verify_assets.py
mkdir gpu.work
mkdir -p output gpu.work/{cache,host-home,tmp,container-tmp}
cache=$run/gpu.work/cache
apptainer=/orcd/software/core/001/pkg/apptainer/1.4.2/bin/apptainer
chmod 700 "$run" output gpu.work
echo "One H200 allocation, Slurm job $SLURM_JOB_ID on $(hostname -s)"

# Start with a clean host/container environment. The researchers' home, checkout,
# account credentials, and answer keys are outside the explicit mounts.
env -i HOME="$run/gpu.work/host-home" PATH=/usr/bin:/bin LANG=C \
    TMPDIR="$run/gpu.work/tmp" APPTAINER_TMPDIR="$run/gpu.work/tmp" \
    APPTAINER_CACHEDIR="$run/gpu.work/cache" APPTAINER_CONFIGDIR="$run/gpu.work/host-home/.apptainer" \
    APPTAINERENV_CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?Slurm did not expose a GPU}" \
    APPTAINERENV_PYTHONPATH=/workspace APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 \
    APPTAINERENV_HOME=/research/cache APPTAINERENV_XDG_CACHE_HOME=/research/cache/xdg \
    APPTAINERENV_HF_HOME=/research/cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 \
    APPTAINERENV_TRANSFORMERS_OFFLINE=1 APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 \
    APPTAINERENV_TRITON_CACHE_DIR=/research/cache/triton \
    APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/research/cache/inductor \
    APPTAINERENV_OMP_NUM_THREADS=4 \
    "$apptainer" exec --nv --containall --cleanenv --no-mount home,cwd,hostfs,bind-paths \
    --bind "$run/code/competition:/workspace/competition:ro,$run/assets/model:$model:ro,$run/adapter:$adapter:ro" \
    --bind "$run/output:/mnt/halo/state_tracking/evals:rw,$cache:/research/cache:rw,$run/gpu.work/container-tmp:/tmp:rw" \
    --pwd /workspace "$run/assets/halo.sif" python -u -m competition.state_tracking.detail_worker --revision "$revision"
cd output/detail-1
sha256sum --check --quiet finished.sha256
