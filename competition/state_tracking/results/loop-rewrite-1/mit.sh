#!/bin/bash
#SBATCH --job-name=halo-loop-rw
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=01:30:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

run=$(realpath -e "${1:?supply the absolute scratch run directory}")
scratch=$(realpath -e "$HOME/orcd/scratch")
[[ -n ${SLURM_JOB_ID:-} && "$run" == "$scratch/loop-rewrite-1" && -O "$run" ]]
cd "$run"
[[ -s assets/halo.sif && -s assets/model-manifest.json && -s assets/halo.sif.sha256 ]]
[[ -s code/competition/role_conflict/varloop_collect.py && -s code/competition/state_tracking/results/loop-rewrite-1/inputs.jsonl && ! -e output && ! -e gpu.work ]]
sha256sum --check --quiet bundle.sha256
revision=$(cat source.revision)
[[ $revision =~ ^[0-9a-f]{40}$ ]]
model=/research/models--thinkingmachines--TML-d24-varloop-research/snapshots/422ff4f8301c1e26ffbc3ec999a16f4bb450e78c
[[ -e snapshot/verified ]]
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
    --bind "$run/code/competition:/workspace/competition:ro,$run/snapshot/models--thinkingmachines--TML-d24-varloop-research:/research/models--thinkingmachines--TML-d24-varloop-research:ro" \
    --bind "$run/output:/research/output:rw,$cache:/research/cache:rw,$run/gpu.work/container-tmp:/tmp:rw" \
    --pwd /workspace "$run/assets/halo.sif" python -u -m competition.state_tracking.loop_rewrite_worker \
    --snapshot "$model" \
    --inputs /workspace/competition/state_tracking/results/loop-rewrite-1/inputs.jsonl \
    --out /research/output/loop-rewrite-1
cd output/loop-rewrite-1
sha256sum one.jsonl three.jsonl five.jsonl run.json > finished.sha256
