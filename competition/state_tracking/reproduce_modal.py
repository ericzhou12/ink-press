"""Run the manifest's run.command once on one H200, from a fresh clone and with an empty model cache.

Clone the commit, then launch from the root of the working checkout:
  git clone --no-local . NEW_DIR && git -C NEW_DIR checkout --detach COMMIT
  HALO_COLD_CHECKOUT=NEW_DIR modal run --detach -m competition.state_tracking.reproduce_modal::rerun \
      --revision COMMIT --adapter OWNER/REPO --adapter-commit HUB_COMMIT --label cold-run-1
`::rehearse` with `--label cold-smoke-1` runs the wrapper's six-question rehearsal the same way. The volume
is this launcher's own and holds no model, so every model file is downloaded by the command.
"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

from competition.role_conflict.modal_app import HALO_IMAGE

from .cold_run import LABEL, build_environment, command, find_output_root, require_clean_checkout, save_output

app = modal.App("halo-cold-rerun", include_source=False)
volume = modal.Volume.from_name("halo-cold-rerun", create_if_missing=True, version=2)
RESULTS = Path("/mnt/cold")
SCRATCH = Path("/scratch")
ARMS = ("release", "adapter")
SAVE_EVERY_S = 300
# A hard stop on GPU spend, in seconds. With both start-up windows the two fit a $50 plan at the listed prices.
TIMEOUTS = {"run": 27900, "smoke": 2700}
RESOURCES = {
    "gpu": "H200",
    "volumes": {str(RESULTS): volume},
    "cpu": (4, 4),
    "memory": (16384, 65536),
    "startup_timeout": 420,
    "retries": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}

image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"PYTHONPATH": "/workspace"})
if modal.is_local():
    if "HALO_COLD_CHECKOUT" not in os.environ:
        raise ValueError("Set HALO_COLD_CHECKOUT to a fresh clone of the commit to run")
    clone = Path(os.environ["HALO_COLD_CHECKOUT"]).resolve()
    # The container imports this launcher from the clone, so the clone has to hold this version of it.
    if (clone / "competition/state_tracking" / Path(__file__).name).read_bytes() != Path(__file__).read_bytes():
        raise ValueError("Launch from a checkout at the commit of the clone: the two hold different launchers")
    # Git's own folder and the two folders of agent-skill links are no part of what the command reads.
    image = image.env({"HALO_COLD_REVISION": require_clean_checkout(clone)}).add_local_dir(
        clone, "/workspace", ignore=[".git", ".agents", ".claude"]
    )


def save_replies(root: Path, out: Path, stop: threading.Event) -> None:
    """Keep the replies written so far on the volume, so a run that is cut short leaves what it measured."""
    while not stop.wait(SAVE_EVERY_S):
        for arm in ARMS:
            replies = root / arm / "replies.jsonl"
            if replies.exists():
                shutil.copyfile(replies, out / f"partial-{arm}.jsonl")
        volume.commit()


def execute(revision: str, adapter: str, adapter_commit: str, label: str, *, smoke: bool) -> None:
    """Run the command once and keep its output under ``label`` on the volume. Raises ValueError on a label of
    the other mode or a clone of another commit, FileExistsError when ``label`` was started before, and
    RuntimeError off an H200 or when the command fails."""
    found = LABEL.fullmatch(label)
    if not found or found[1] != ("smoke" if smoke else "run"):
        raise ValueError(f"Expected a label like cold-{'smoke' if smoke else 'run'}-1, got {label!r}")
    if os.environ.get("HALO_COLD_REVISION") != revision:
        raise ValueError(f"The image holds a clone of {os.environ.get('HALO_COLD_REVISION')}, not {revision}")
    out = RESULTS / label
    # Modal starts a preempted input again. The second start stops here, before any model loads.
    out.mkdir(parents=True, exist_ok=False)
    words = command(adapter, adapter_commit, smoke=smoke)
    record = {"label": label, "revision": revision, "command": " ".join(words), "image": HALO_IMAGE}
    record["provider"] = {
        "function_call_id": modal.current_function_call_id(),
        "input_id": modal.current_input_id(),
        "task_id": os.environ.get("MODAL_TASK_ID"),
    }
    (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    volume.commit()
    record["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    if "H200" not in record["gpu"]:
        raise RuntimeError(f"Expected one H200, got {record['gpu']}")
    (SCRATCH / "tmp").mkdir(parents=True)
    stop = threading.Event()
    saver = None
    root = None
    started = time.monotonic()
    process = subprocess.Popen(
        words,
        cwd="/workspace",
        env=build_environment(dict(os.environ), SCRATCH),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if root is None and (root := find_output_root(line)) is not None:
                saver = threading.Thread(target=save_replies, args=(root, out, stop), daemon=True)
                saver.start()
        record["returncode"] = process.wait()
        record["elapsed_seconds"] = time.monotonic() - started
    finally:
        stop.set()
        if saver is not None:
            saver.join()
        if root is not None and root.is_dir():
            save_output(root, out)
        (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()
    if record["returncode"] != 0 or not (out / "output" / "finished.json").is_file():
        raise RuntimeError(f"The command ended with status {record['returncode']} and no finished.json")


@app.function(image=image, timeout=TIMEOUTS["run"], **RESOURCES)
def rerun(revision: str, adapter: str, adapter_commit: str, label: str) -> None:
    execute(revision, adapter, adapter_commit, label, smoke=False)


@app.function(image=image, timeout=TIMEOUTS["smoke"], **RESOURCES)
def rehearse(revision: str, adapter: str, adapter_commit: str, label: str) -> None:
    execute(revision, adapter, adapter_commit, label, smoke=True)
