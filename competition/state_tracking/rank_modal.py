"""Run one RANK-DIRECTION-1 arm directly via Modal's detached function entry point.

After ownership, credit and clean revision checks, invoke each arm-specific function once.
Collect only raw replies. The offline readout runs after all raw files have been preserved.
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import modal

from . import rank_direction
from .crux_modal import verify_host
from .modal_app import DATA, PROJECT, RELEASE_SNAPSHOT, ROOT, dataset, image, train, volume, volumes
from .shuffle_modal import requests_for, sha
from .shuffle_readout import DEV, ROSTER

STUDY = "rank-direction-1"
AUDIT = DEV.parent / STUDY / "audit.json"
TIMEOUTS = rank_direction.TIMEOUTS
app = modal.App(f"halo-{STUDY}")


def prepare(arm: str, target: Path) -> tuple[Path, dict]:
    """Verify all frozen files, then stage only this arm and the common validation split."""
    if arm not in rank_direction.ARMS:
        raise ValueError("Unregistered arm")
    if sha(DEV / "release/items.jsonl") != ROSTER:
        raise ValueError("Development roster changed")
    frozen = json.loads(AUDIT.read_text())
    files, audit = rank_direction.prepare()
    if any(audit[k] != frozen[k] for k in ("sha256", "training_seed", "recipe_sha256")):
        raise ValueError("Training inputs differ from the registration")
    target.mkdir(parents=True, exist_ok=False)
    rows = target / f"{arm}.jsonl"
    validation = target / f"{rows.name}.validation"
    for dest, name in ((rows, rows.name), (validation, "validation.jsonl")):
        dest.write_bytes(files[name])
        if sha(dest) != frozen["sha256"][name]:
            raise ValueError(f"Changed data at {dest}")
    return rows, {
        "arm": arm,
        "training_seed": audit["training_seed"],
        "recipe_sha256": audit["recipe_sha256"],
        "data_sha256": audit["sha256"],
        "rows_sha256": sha(rows),
        "validation_sha256": sha(validation),
    }


def _write(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def _collect_raw(args: list[str], out: Path, started: float, timeout: int) -> None:
    if time.monotonic() - started >= timeout - 120:
        raise TimeoutError("No collection time remains")
    path = out / "replies.jsonl"
    with subprocess.Popen(args) as process:
        try:
            while process.poll() is None:
                remaining = timeout - (time.monotonic() - started) - 120
                if remaining <= 0:
                    raise TimeoutError("Stopping collection to preserve partial replies")
                try:
                    process.wait(timeout=min(60, remaining))
                except subprocess.TimeoutExpired:
                    n = path.read_bytes().count(b"\n") if path.exists() else 0
                    sys.stdout.write(f"{out.name} {n}/60 replies\n")
                    sys.stdout.flush()
                    volume.commit()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)
    replies = [json.loads(line) for line in path.read_bytes().splitlines()]
    ids = [json.loads(line)["item_id"] for line in (out / "inputs.jsonl").read_bytes().splitlines()]
    if len(ids) != 60 or [(r["item_id"], r["seed"]) for r in replies] != [(uid, 0) for uid in ids]:
        raise ValueError("Incomplete or mismatched development replies")
    if any(r["error"] is not None or type(r["seed"]) is not int for r in replies):
        raise ValueError("Failed development requests")


def _run(arm: str, revision: str) -> None:
    started = time.monotonic()
    if arm not in rank_direction.ARMS or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a registered arm and full source revision")
    volume.reload()
    label = f"{STUDY}-{arm}"
    out = PROJECT / "evals" / label
    checkpoint = PROJECT / "checkpoints" / label / "checkpoint-71"
    source = DATA / f"{label}-source"
    if any(p.exists() for p in (out, checkpoint.parent, source, DATA / label, PROJECT / "tmp" / f"{label}-baked")):
        raise FileExistsError("Refusing to replace a previous run")
    out.mkdir(parents=True, exist_ok=False)
    job = {"arm": arm, "revision": revision, "label": label, "hardware": "H200", "timeout": TIMEOUTS[arm]}
    _write(out / "job.json", job)
    volume.commit()
    try:
        verify_host()
        os.environ["HF_DATASETS_CACHE"] = f"/tmp/{label}-datasets"
        for folder in (ROOT / "tmp", ROOT / "hf/datasets"):
            folder.mkdir(parents=True, exist_ok=True)
        rows, record = prepare(arm, source)
        record["revision"] = revision
        _write(out / "training.json", record)
        volume.commit()
        dataset.local(rows=str(rows.relative_to(DATA)), name=label)
        train.local(dataset=label, run=label, overrides=f"--seed={record['training_seed']}")
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state["global_step"] != 71 or state["max_steps"] != 71:
            raise ValueError("Expected 71 completed optimizer steps")
        files = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json")
        record["checkpoint_sha256"] = {name: sha(checkpoint / name) for name in files}
        record["steps"] = state["global_step"]
        record["seconds_through_training"] = time.monotonic() - started
        args = requests_for(out, checkpoint)
        record["collection"] = args
        _write(out / "training.json", record)
        settings = {
            "model": str(RELEASE_SNAPSHOT),
            "adapter": str(checkpoint),
            "temperature": 0.7,
            "seeds": [0],
            "extra_body": {"reasoning_effort": "minimal"},
            "max_tokens": 768,
            "generated": {
                "split": "dev",
                "item_seed": 0,
                "n_sets": 10,
                "draft_sentence": False,
                "sha256": ROSTER,
                "roster_sha256": ROSTER,
            },
        }
        _write(out / "report.json", settings)
        volume.commit()
        _collect_raw(args, out, started, TIMEOUTS[arm])
        _write(out / "finished.json", job | {"elapsed_seconds": time.monotonic() - started, "replies": 60})
    finally:
        volume.commit()


RESOURCES = {
    "image": image,
    "volumes": volumes,
    "gpu": "H200",
    "cpu": (4, 4),
    "memory": (16384, 65536),
    "env": {"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    "startup_timeout": 420,
    "retries": 0,
    "max_containers": 1,
    "scaledown_window": 2,
}


@app.function(timeout=TIMEOUTS["ordinary"], **RESOURCES)
def collect_ordinary(revision: str) -> None:
    os.chdir("/workspace")
    _run("ordinary", revision)


@app.function(timeout=TIMEOUTS["permuted"], **RESOURCES)
def collect_permuted(revision: str) -> None:
    os.chdir("/workspace")
    _run("permuted", revision)


@app.function(timeout=TIMEOUTS["reversed"], **RESOURCES)
def collect_reversed(revision: str) -> None:
    os.chdir("/workspace")
    _run("reversed", revision)
