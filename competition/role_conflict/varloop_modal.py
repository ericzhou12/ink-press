"""Owner-operated, single-attempt Modal worker for the frozen passive reading pilot."""

import os
import subprocess
import sys
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
PACKAGE = "competition/role_conflict"
VOLUME_ROOT = Path("/mnt/halo")
OUTPUT = VOLUME_ROOT / "role_conflict/evals/varloop-read-1"
MODULES = (
    "__init__.py",
    "varloop_modal.py",
    "varloop_collect.py",
    "varloop_reading.py",
    "fixture_baseline.py",
    "inventory_transfer.py",
    "utility_controls.py",
    "paired_precision.py",
)
app = modal.App("varloop-read-1", include_source=False)
volume = modal.Volume.from_name("halo-runs", create_if_missing=False)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/workspace", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HOME": "/tmp/varloop-model-cache"})
)
for filename in MODULES:
    image = image.add_local_file(Path(__file__).with_name(filename), f"/workspace/{PACKAGE}/{filename}")


@app.function(
    image=image,
    gpu="H200",
    cpu=(2, 4),
    memory=(16384, 65536),
    volumes={str(VOLUME_ROOT): volume},
    max_containers=1,
    retries=0,
    startup_timeout=120,
    timeout=1800,
    single_use_containers=True,
)
def _once(claim: modal.Dict) -> str:
    # Modal can reschedule a preempted input even when application retries are disabled.
    if not claim.put("started", True, skip_if_exists=True):
        raise RuntimeError("The one authorized worker attempt already started.")
    os.chdir("/workspace")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    volume.commit()
    inputs = OUTPUT / "inputs.jsonl"
    try:
        with inputs.open("xb") as out:
            subprocess.run(
                [sys.executable, "-m", "competition.role_conflict.varloop_reading", "generate"],
                stdout=out,
                check=True,
            )
        # Leave time to persist partial output before the function timeout.
        raw = OUTPUT / "raw"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "competition.role_conflict.varloop_collect",
                "--run",
                "--allow-download",
                "--inputs",
                str(inputs),
                "--out",
                str(raw),
            ],
            check=True,
            timeout=1710,
        )
        score = subprocess.run(
            [
                sys.executable,
                "-m",
                "competition.role_conflict.varloop_reading",
                "grade",
                "--one",
                str(raw / "one.jsonl"),
                "--two",
                str(raw / "two.jsonl"),
                "--three",
                str(raw / "three.jsonl"),
            ],
            stdout=subprocess.PIPE,
            check=True,
        )
        (OUTPUT / "scores.json").write_bytes(score.stdout)
    finally:
        volume.commit()
    return str(OUTPUT.relative_to(VOLUME_ROOT))


@app.local_entrypoint()
def main():
    """Start only in the agreed payer's workspace. The output path is exclusive to this one experiment."""
    # The atomic claim is shared by infrastructure replays of this invocation; its lifetime ends with the caller.
    with modal.Dict.ephemeral() as claim:
        sys.stdout.write(f"{_once.remote(claim)}\n")
