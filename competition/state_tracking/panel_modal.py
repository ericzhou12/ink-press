"""Mount only the frozen request file and inference dependencies on one H200."""

import os
from pathlib import Path

import modal

from . import gym_transfer_worker as gym
from . import panel_worker as worker


def configure(panel, module):
    switch = panel in worker.QUERY_SWITCH
    name = "query-switch-1" if switch else panel.label
    app = modal.App(f"rex-halo-{name}", include_source=False)
    volume = modal.Volume.from_name("halo-runs", create_if_missing=False, version=2)
    # Match the original MIT image. The replies CLI imports score.load_items, which also imports grade.
    image = (
        modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
        .entrypoint([])
        .env(
            {
                "PYTHONPATH": "/workspace",
                "HALO_IN_CONTAINER": "1",
                "HALO_DATA_ROOT": str(gym.ROOT),
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        )
    )
    for source in (
        "competition/role_conflict/__init__.py",
        "competition/role_conflict/endpoint.py",
        "competition/role_conflict/grade.py",
        "competition/role_conflict/local_model.py",
        "competition/role_conflict/replies.py",
        "competition/role_conflict/score.py",
        "competition/state_tracking/__init__.py",
        "competition/state_tracking/gym_transfer_worker.py",
        "competition/state_tracking/reward_transfer_worker.py",
        "competition/state_tracking/panel_worker.py",
        "competition/state_tracking/panel_modal.py",
        f"competition/state_tracking/{module}_modal.py",
    ):
        image = image.add_local_file(source, f"/workspace/{source}")

    if modal.is_local():
        image = image.add_local_dir("halo", "/workspace/halo", ignore=["**/__pycache__/**", "**/*.pyc"])
        paths = {
            worker.XRD: "HALO_XRD_INPUT",
            worker.XRD_ADAPTER_PILOT: "HALO_XRD_ADAPTER_INPUT",
            worker.TWO_SOURCES: "HALO_TWO_SOURCES_INPUT",
        }
        if switch:
            folder = Path(os.environ["HALO_QUERY_INPUTS"]).resolve()
            for index, part in enumerate(worker.QUERY_SWITCH):
                source_path = folder / f"{index}.jsonl"
                worker.requests(part, source_path.read_bytes())
                image = image.add_local_file(source_path, f"/workspace/{part.filename}")
        else:
            source_path = Path(os.environ[paths[panel]] if panel in paths else panel.filename).resolve()
            worker.requests(panel, source_path.read_bytes())
            image = image.add_local_file(source_path, f"/workspace/{panel.filename}")

    return (
        app,
        volume,
        app.function(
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
            timeout=panel.timeout,
            max_containers=len(worker.QUERY_SWITCH) if switch else 1,
            retries=0,
            scaledown_window=2,
        ),
    )
