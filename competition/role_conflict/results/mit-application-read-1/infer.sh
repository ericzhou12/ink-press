#!/bin/bash
#SBATCH --job-name=halo-app-read
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

run=$(realpath -e "${1:?supply the absolute scratch run directory}")
scratch=$(realpath -e "$HOME/orcd/scratch")
[[ -n ${SLURM_JOB_ID:-} && "$run" == "$scratch"/* && -O "$run" ]]
cd "$run"
[[ -s assets/halo.sif && -s assets/model-manifest.json && -s assets/halo.sif.sha256 ]]
[[ -s code/collect.py && -s inputs/inputs.jsonl && ! -e output && ! -e gpu.work ]]
mkdir gpu.work
mkdir -p output gpu.work/{cache,host-home,tmp}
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
    APPTAINERENV_PYTHONPATH=/research/code:/workspace APPTAINERENV_PYTHONDONTWRITEBYTECODE=1 \
    APPTAINERENV_HOME=/research/cache APPTAINERENV_XDG_CACHE_HOME=/research/cache/xdg \
    APPTAINERENV_HF_HOME=/research/cache/hf APPTAINERENV_HF_HUB_OFFLINE=1 \
    APPTAINERENV_TRANSFORMERS_OFFLINE=1 APPTAINERENV_HF_HUB_DISABLE_TELEMETRY=1 \
    APPTAINERENV_TRITON_CACHE_DIR=/research/cache/triton \
    APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=/research/cache/inductor \
    APPTAINERENV_OMP_NUM_THREADS=4 \
    "$apptainer" exec --nv --containall --cleanenv --no-mount home,cwd,hostfs,bind-paths \
    --bind "$run/code:/research/code:ro,$run/inputs:/research/inputs:ro,$run/assets/model:/research/model:ro" \
    --bind "$run/output:/research/output:rw,$cache:/research/cache:rw" --pwd /research/code \
    "$run/assets/halo.sif" /bin/bash -ec '
        nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
        python -c "import sys, torch, transformers
print(sys.version, torch.__version__, torch.version.cuda, transformers.__version__, flush=True)
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError(\"Expected exactly one visible CUDA device\")
p = torch.cuda.get_device_properties(0)
print(p, flush=True)
if \"H200\" not in p.name or p.total_memory < 100 * 2**30:
    raise RuntimeError(\"Expected a full H200 GPU\")"
        exec python /research/code/collect.py --model /research/model \
            --inputs /research/inputs/inputs.jsonl --out /research/output
    '
