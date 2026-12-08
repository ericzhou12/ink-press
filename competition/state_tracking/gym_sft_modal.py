"""Single GYM-SFT-1 function for a detached launch. Mount only the blind prompts and inference code."""

import time
from pathlib import Path

import modal

from . import gym_sft_worker as worker
from . import gym_transfer_worker as gym

app = modal.App("rex-halo-gym-sft-1", include_source=False)
volume = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)
# Match the original MIT image. The replies CLI imports score.load_items, which also imports grade.
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace"})
)
for source in (
    gym.INPUT,
    "competition/role_conflict/__init__.py",
    "competition/role_conflict/endpoint.py",
    "competition/role_conflict/grade.py",
    "competition/role_conflict/local_model.py",
    "competition/role_conflict/replies.py",
    "competition/role_conflict/score.py",
    "competition/state_tracking/__init__.py",
    "competition/state_tracking/gym_transfer_worker.py",
    "competition/state_tracking/reward_transfer_worker.py",
    "competition/state_tracking/gym_sft_worker.py",
    "competition/state_tracking/gym_sft_modal.py",
):
    image = image.add_local_file(source, f"/workspace/{source}")


@app.function(
    image=image,
    gpu="H200",
    volumes={str(gym.ROOT): volume},
    cpu=(4, 4),
    memory=(16384, 65536),
    env={
        "HF_HOME": str(gym.ROOT / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    },
    startup_timeout=420,
    timeout=worker.TIMEOUT,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def collect(revision: str) -> None:
    started = time.monotonic()
    volume.reload()
    worker.measure(revision, (Path("/workspace") / gym.INPUT).read_bytes(), started, commit=volume.commit)
