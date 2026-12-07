"""Collect one frozen CRUXEval-O pilot arm on Modal without the answer key or a grader."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

from competition.role_conflict.modal_app import RELEASE_SNAPSHOT, ROOT, halo_image, volume

INPUT_HASH = "e22c379f05f8e31c792888977cb10a80a4ada843323f645a410e88c956341919"
CONFIG_HASH = "878cb94d95aedad04868047feb2cb860f87d60421d9f028c4b997a220bc653b0"
ADAPTERS = {
    "grpo": ("e-grpo-1/checkpoint-71", "452cac0555a3068da613622e67712ccbf0c80a3633e14779148014e9d95677ee"),
    "sft": ("e-sft-2/checkpoint-72", "0290ba7a71564ea1aa896efe51dec4cf966f6b44ec10e8cd1b0151c712329db5"),
}
TIMEOUT = 4500
app = modal.App("rex-halo-crux-o-1")


def verify_request(arm: str, data: bytes) -> list[str]:
    if arm not in ("release", *ADAPTERS) or hashlib.sha256(data).hexdigest() != INPUT_HASH:
        raise ValueError("Unregistered arm or changed CRUXEval-O requests")
    rows = [json.loads(line) for line in data.splitlines()]
    ids = [row["item_id"] for row in rows]
    if len(ids) != 32 or len(set(ids)) != len(ids) or any(set(r) != {"item_id", "messages"} for r in rows):
        raise ValueError("Expected 32 unique requests without answer keys")
    return ids


def verify_host() -> None:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    name, free = gpu.split(",")
    ram = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if "H200" not in name or int(free) < 100_000 or ram < 8 * 1024**2 or shutil.disk_usage("/tmp").free < 10 * 1024**3:
        raise RuntimeError(f"Insufficient resources, GPU {gpu}, available RAM {ram} KiB")
    index = json.loads((RELEASE_SNAPSHOT / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if not (RELEASE_SNAPSHOT / shard).stat().st_size:
            raise ValueError(f"Empty model shard {shard}")


def command(arm: str, out: Path) -> list[str]:
    args = [
        "python",
        "-u",
        "-m",
        "competition.role_conflict.replies",
        "--local-model",
        str(RELEASE_SNAPSHOT),
        "--items",
        str(out / "inputs.jsonl"),
        "--out",
        str(out / "replies.jsonl"),
        "--seeds",
        "0",
        "--temperature",
        "0.7",
        "--concurrency",
        "1",
        "--max-tokens",
        "768",
        "--retries",
        "1",
        "--extra-body",
        '{"reasoning_effort":"minimal"}',
    ]
    if arm != "release":
        checkpoint, weights = ADAPTERS[arm]
        folder = ROOT / "state_tracking" / "checkpoints" / checkpoint
        for file, expected in (("adapter_config.json", CONFIG_HASH), ("adapter_model.safetensors", weights)):
            if hashlib.sha256((folder / file).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unexpected {file} for {arm}")
        args.extend(["--adapter", str(folder)])
    return args


@app.function(
    image=halo_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    cpu=(4, 4),
    memory=(16384, 65536),
    env={"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    startup_timeout=300,
    timeout=TIMEOUT,
    max_containers=1,
    retries=0,
    scaledown_window=2,
)
def collect(arm: str, data: bytes) -> None:
    started = time.monotonic()
    ids = verify_request(arm, data)
    out = ROOT / "state_tracking" / "evals" / f"crux-o-1-{arm}"
    out.mkdir(exist_ok=False, parents=True)
    (out / "inputs.jsonl").write_bytes(data)
    volume.commit()
    verify_host()
    args = command(arm, out)
    path = out / "replies.jsonl"
    sys.stdout.write(f"Verified {arm} requests, host and model files.\n")
    with subprocess.Popen(args, cwd="/workspace") as process:
        while process.poll() is None:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - started
                count = path.read_bytes().count(b"\n") if path.exists() else 0
                sys.stdout.write(f"{arm} {count}/{len(ids)} saved after {elapsed:.0f}s\n")
                sys.stdout.flush()
                if elapsed > TIMEOUT - 125:
                    process.kill()
                    process.wait()
                volume.commit()
    volume.commit()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, args)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [(r["item_id"], r["seed"]) for r in rows] != [(i, 0) for i in ids] or any(r.get("error") for r in rows):
        raise ValueError("Incomplete data. Preserve the saved replies and report missing observations.")
    sys.stdout.write(f"{arm} complete, {len(rows)} requests saved.\n")


@app.local_entrypoint()
def run(arm: str, inputs: str) -> None:
    data = Path(inputs).read_bytes()
    verify_request(arm, data)
    collect.remote(arm, data)
