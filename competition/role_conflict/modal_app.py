"""Modal entry points for the role-conflict project: the CPU preflight and one-GPU offline-GRPO training.

Not run yet. From the root of the checkout, after `modal setup` and
`modal secret create huggingface-secret HF_TOKEN=hf_...`:

  modal volume put halo-runs /tmp/role_conflict/grpo_balanced.jsonl /role_conflict/data/grpo_balanced.jsonl
  modal run competition/role_conflict/modal_app.py::preflight --dataset grpo_balanced.jsonl
  modal run competition/role_conflict/modal_app.py::train --dataset grpo_balanced.jsonl --run balanced-r1 --max-steps 10
"""

import os
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # Hopper: H100 and H200
GPU = os.environ.get("ROLE_CONFLICT_GPU", "H200")
ROOT = Path("/mnt/halo")
DATA = ROOT / "role_conflict" / "data"
PACKAGE = "competition/role_conflict"

app = modal.App("role-conflict")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": str(ROOT / "hf"),
            "HF_DATASETS_CACHE": str(ROOT / "hf" / "datasets"),
            "TMPDIR": str(ROOT / "tmp"),
            "HALO_DATA_ROOT": str(ROOT),
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(PACKAGE, f"/workspace/{PACKAGE}")
)
shared = {
    "image": image,
    "volumes": {str(ROOT): volume},
    "secrets": [modal.Secret.from_name("huggingface-secret")],
}


def _prepare() -> None:
    for directory in (ROOT / "hf" / "datasets", ROOT / "tmp", ROOT / "role_conflict" / "checkpoints", DATA):
        directory.mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")


@app.function(**shared, cpu=4, memory=16384, timeout=1800)
def preflight(dataset: str) -> None:
    """Render every row of ``dataset`` (a file under the volume's role_conflict/data) as training would."""
    _prepare()
    subprocess.run(["python", f"{PACKAGE}/preflight.py", "--dataset", str(DATA / dataset)], check=True)


@app.function(**shared, gpu=GPU, timeout=6 * 3600)
def train(dataset: str, run: str, max_steps: int = 0) -> None:
    """Offline GRPO on ``dataset``; checkpoints land under role_conflict/checkpoints/``run`` on the volume.
    ``max_steps`` above 0 is a smoke test: that many steps and no checkpoint."""
    _prepare()
    recipe = Path(f"{PACKAGE}/inkling2-mini-offline-grpo-lora.yaml").read_text()
    placeholder = "path/to/role_conflict_offline_grpo.jsonl"
    if placeholder not in recipe:
        raise ValueError(f"the recipe no longer holds the dataset placeholder {placeholder!r}")
    config = Path("/tmp") / f"{run}.yaml"
    config.write_text(recipe.replace(placeholder, str(DATA / dataset)))
    command = [
        "python",
        "scripts/training/grpo/offline.py",
        str(config),
        f"--output_dir={ROOT / 'role_conflict' / 'checkpoints' / run}",
        "--report_to=none",
    ]
    if max_steps > 0:
        command += [f"--max_steps={max_steps}", "--save_strategy=no", "--eval_strategy=no"]
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], check=True)
    try:
        subprocess.run(command, check=True)
    finally:
        volume.commit()
