"""Bound the paired development measurement to one detached worker and one fresh output directory."""

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import modal

from .crux_modal import verify_host
from .evaluate import ADAPTER_CONFIG, ADAPTER_WEIGHTS, dump, generate
from .modal_app import PROJECT, evaluate_pair, image, volume, volumes

app = modal.App("halo-paired-dev-1")
LABEL = "paired-dev-1"
ADAPTER = "e-grpo-1/checkpoint-71"
ROSTER = "90249d67c9e713804a2f6008ddc29831554c5a391db0aa4a5fe9baf8d9dda6cf"
WEIGHTS = "452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee"
CONFIG = "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0"
TIMEOUT = 29000


def check_inputs(checkpoint: Path) -> None:
    if hashlib.sha256(dump(generate("dev", 10, 0)).encode()).hexdigest() != ROSTER:
        raise ValueError("Different development roster")
    for name, digest in ((ADAPTER_WEIGHTS, WEIGHTS), (ADAPTER_CONFIG, CONFIG)):
        if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Different checkpoint file {name}")


def progress(out: Path, stop: threading.Event) -> None:
    while not stop.wait(300):
        for arm in ("release", "adapter"):
            path = out / arm / "replies.jsonl"
            if path.exists():
                with path.open("rb") as lines:
                    count = sum(line.endswith(b"\n") for line in lines)
                sys.stdout.write(f"{LABEL} {arm} {count}/180\n")
                sys.stdout.flush()


@app.function(
    image=image,
    volumes=volumes,
    gpu="H200",
    cpu=(4, 4),
    memory=(16384, 65536),
    env={"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    timeout=TIMEOUT,
    startup_timeout=420,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def measure(revision: str) -> None:
    """Run evaluate_pair in this process. A replay cannot overwrite a partial measurement."""
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected full source revision")
    os.chdir("/workspace")
    out = PROJECT / "evals" / LABEL
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    record = {"revision": revision, "label": LABEL, "timeout": TIMEOUT, "hardware": "H200"}
    (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    volume.commit()
    verify_host()
    check_inputs(PROJECT / "checkpoints" / ADAPTER)
    sys.stdout.write(f"{LABEL} inputs verified at {revision}\n")
    sys.stdout.flush()
    stop = threading.Event()
    monitor = threading.Thread(target=progress, args=(out, stop), daemon=True)
    monitor.start()
    try:
        evaluate_pair.local(
            label=LABEL,
            adapter=ADAPTER,
            split="dev",
            item_seed=0,
            n_sets=10,
            seeds="0 1 2",
            expect_sha256=ROSTER,
            expect_adapter_sha256=WEIGHTS,
            expect_adapter_config_sha256=CONFIG,
        )
        paired = json.loads((out / "compare.json").read_text())
        if paired["both_graded"] != 180 or paired["scheduled_pairs"] != 180:
            raise RuntimeError("Incomplete paired evaluation")
        record["elapsed_seconds"] = time.monotonic() - started
        (out / "finished.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        stop.set()
        monitor.join()
        volume.commit()
