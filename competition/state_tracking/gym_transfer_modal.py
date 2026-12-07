"""Modal entry point for the same blind collector used on MIT."""

import time
from pathlib import Path

import modal

from competition.role_conflict.modal_app import RELEASE_SNAPSHOT, ROOT, halo_image, volume

from . import gym_transfer_worker as worker
from .gym_transfer_worker import REQUEST_SHA as REQUEST_SHA
from .gym_transfer_worker import validate as validate

if (ROOT, RELEASE_SNAPSHOT) != (worker.ROOT, worker.RELEASE_SNAPSHOT):
    raise ValueError("Modal storage differs from the registered transfer paths")

app = modal.App("halo-gym-transfer-1")
# Only the worker and its host checks are needed from this package, never the answer-key machinery.
image = halo_image.add_local_file(worker.INPUT, f"/workspace/{worker.INPUT}")
for source in ("__init__.py", "gym_transfer_worker.py", "gym_transfer_modal.py"):
    rel = f"competition/state_tracking/{source}"
    image = image.add_local_file(rel, f"/workspace/{rel}")


@app.function(
    image=image,
    gpu="H200",
    volumes={str(ROOT): volume},
    cpu=(4, 4),
    memory=(16384, 65536),
    env={"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    startup_timeout=420,
    timeout=worker.TIMEOUT,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def collect(revision: str) -> None:
    started = time.monotonic()
    volume.reload()
    worker.measure(revision, (Path("/workspace") / worker.INPUT).read_bytes(), started, commit=volume.commit)
