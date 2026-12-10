"""Run the manifest's run.command once on one H200, from a fresh clone and with an empty model cache.

Clone the commit, then launch from the root of the working checkout:
  git clone --no-local . NEW_DIR && git -C NEW_DIR checkout --detach COMMIT
  HALO_COLD_CHECKOUT=NEW_DIR modal run --detach -m competition.state_tracking.reproduce_modal::rerun \
      --revision COMMIT --adapter OWNER/REPO --adapter-commit HUB_COMMIT --label cold-run-1
`::rehearse` with `--label cold-smoke-1` runs the wrapper's six-question rehearsal the same way, and
`::preflight --revision COMMIT --label cold-preflight-1` checks the clone, the claim and the command's
environment on a CPU, with no model and no adapter. The volume is this launcher's own and holds no model, so
every model file is downloaded by the command.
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
from .evaluate import release_of_recipe

app = modal.App("halo-cold-rerun", include_source=False)
volume = modal.Volume.from_name("halo-cold-rerun", create_if_missing=True, version=2)
RESULTS = Path("/mnt/cold")
SCRATCH = Path("/scratch")
WORKSPACE = "/workspace"
ARMS = ("release", "adapter")
SAVE_EVERY_S = 300
# A hard stop on GPU spend, in seconds. With both start-up windows the two fit a $50 plan at the listed prices.
TIMEOUTS = {"run": 27900, "smoke": 2700, "preflight": 600}
ONCE = {
    "volumes": {str(RESULTS): volume},
    "startup_timeout": 420,
    "retries": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}
RESOURCES = {"gpu": "H200", "cpu": (4, 4), "memory": (16384, 65536), **ONCE}
# Where the command would import the two packages from, and one small file of the pinned base model fetched
# with no token: what a run needs before any model loads.
PROBE = """
import importlib.util, json, sys
from huggingface_hub import hf_hub_download
found = {name: importlib.util.find_spec(name).origin for name in ("halo", "competition.state_tracking")}
found["config"] = hf_hub_download(sys.argv[1], "config.json", revision=sys.argv[2], token=False)
print(json.dumps(found))
"""

image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"PYTHONPATH": WORKSPACE})
if modal.is_local():
    if "HALO_COLD_CHECKOUT" not in os.environ:
        raise ValueError("Set HALO_COLD_CHECKOUT to a fresh clone of the commit to run")
    clone = Path(os.environ["HALO_COLD_CHECKOUT"]).resolve()
    # The container imports this launcher from the clone, so the clone has to hold this version of it.
    if (clone / "competition/state_tracking" / Path(__file__).name).read_bytes() != Path(__file__).read_bytes():
        raise ValueError("Launch from a checkout at the commit of the clone: the two hold different launchers")
    # Git's own folder and the two folders of agent-skill links are no part of what the command reads.
    image = image.env({"HALO_COLD_REVISION": require_clean_checkout(clone)}).add_local_dir(
        clone, WORKSPACE, ignore=[".git", ".agents", ".claude"]
    )


def save_replies(root: Path, out: Path, stop: threading.Event) -> None:
    """Keep the replies written so far on the volume, so a run that is cut short leaves what it measured."""
    while not stop.wait(SAVE_EVERY_S):
        for arm in ARMS:
            replies = root / arm / "replies.jsonl"
            if replies.exists():
                shutil.copyfile(replies, out / f"partial-{arm}.jsonl")
        volume.commit()


def claim(revision: str, label: str, mode: str, words: list[str]) -> tuple[Path, dict]:
    """Start ``label`` once: its folder on the volume and its first job record. Raises ValueError on a label of
    another mode or a clone of another commit, and FileExistsError when ``label`` was started before."""
    found = LABEL.fullmatch(label)
    if not found or found[1] != mode:
        raise ValueError(f"Expected a label like cold-{mode}-1, got {label!r}")
    if os.environ.get("HALO_COLD_REVISION") != revision:
        raise ValueError(f"The image holds a clone of {os.environ.get('HALO_COLD_REVISION')}, not {revision}")
    out = RESULTS / label
    # Modal starts a preempted input again. The second start stops here, before any model loads.
    out.mkdir(parents=True, exist_ok=False)
    # The record reads as not passed until the end, so one left by a start that was cut short says so.
    record = {"label": label, "passed": False, "revision": revision, "command": " ".join(words), "image": HALO_IMAGE}
    record["provider"] = {
        "function_call_id": modal.current_function_call_id(),
        "input_id": modal.current_input_id(),
        "task_id": os.environ.get("MODAL_TASK_ID"),
    }
    (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    volume.commit()
    (SCRATCH / "tmp").mkdir(parents=True)
    return out, record


def execute(revision: str, adapter: str, adapter_commit: str, label: str, *, smoke: bool) -> None:
    """Run the command once and keep its output under ``label`` on the volume. Raises as ``claim`` does, and
    RuntimeError off an H200 or when the command fails."""
    words = command(adapter, adapter_commit, smoke=smoke)
    out, record = claim(revision, label, "smoke" if smoke else "run", words)
    record["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    if "H200" not in record["gpu"]:
        raise RuntimeError(f"Expected one H200, got {record['gpu']}")
    stop = threading.Event()
    saver = None
    root = None
    started = time.monotonic()
    process = subprocess.Popen(
        words,
        cwd=WORKSPACE,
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
        record["passed"] = record.get("returncode") == 0 and (out / "output" / "finished.json").is_file()
        (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
        volume.commit()
    if not record["passed"]:
        raise RuntimeError(f"The command ended with status {record['returncode']} or left no finished.json")


@app.function(image=image, timeout=TIMEOUTS["run"], **RESOURCES)
def rerun(revision: str, adapter: str, adapter_commit: str, label: str) -> None:
    execute(revision, adapter, adapter_commit, label, smoke=False)


@app.function(image=image, timeout=TIMEOUTS["smoke"], **RESOURCES)
def rehearse(revision: str, adapter: str, adapter_commit: str, label: str) -> None:
    execute(revision, adapter, adapter_commit, label, smoke=True)


@app.function(image=image, timeout=TIMEOUTS["preflight"], cpu=(2, 2), memory=(4096, 4096), **ONCE)
def preflight(revision: str, label: str) -> None:
    """Check on a CPU what a run does before any model loads: the clone at /workspace, the claim, the wrapper
    starting from the command's environment, and an anonymous download into the scratch cache. Raises as
    ``claim`` does, and RuntimeError when a package or the download lands outside the clone or the scratch."""
    words = [*command("OWNER/REPO", "COMMIT", smoke=False)[:3], "--help"]
    out, record = claim(revision, label, "preflight", words)
    environment = build_environment(dict(os.environ), SCRATCH)
    started = time.monotonic()
    subprocess.run(words, cwd=WORKSPACE, env=environment, check=True, stdout=subprocess.DEVNULL)
    probe = ["python", "-c", PROBE, *release_of_recipe()]
    found = json.loads(subprocess.check_output(probe, cwd=WORKSPACE, env=environment, text=True))
    wanted = {
        "halo": f"{WORKSPACE}/halo/",
        "competition.state_tracking": f"{WORKSPACE}/competition/state_tracking/",
        "config": f"{SCRATCH}/hf/",
    }
    outside = [name for name, folder in wanted.items() if not str(found[name]).startswith(folder)]
    record |= {
        "found": found,
        "outside": outside,
        "passed": not outside,
        "elapsed_seconds": time.monotonic() - started,
    }
    (out / "job.json").write_text(json.dumps(record, indent=2) + "\n")
    volume.commit()
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    if outside:
        raise RuntimeError(f"Resolved outside the clone or the scratch cache: {outside} in {found}")
